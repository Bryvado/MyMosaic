"""Performance log: where a run's time goes, window by window.

A run that starts fast and grinds toward nothing leaves no evidence behind:
the iteration rate on screen is one number, and by the time it is bad the
question is *what changed*, which one number cannot answer. This module keeps
the answer. The run loop feeds it timings and counts, and every few seconds of
wall time it appends one CSV row to ``output/run_logs/<stamp>_perf.csv``, with
the run's settings beside it in ``<stamp>_perf.json``. ``mosaic.perf_report``
turns the pair into a plain-text diagnosis, over SSH, while the run is live.

How the time is attributed. The loop is cut into buckets by *laps*: each
``lap`` charges everything since the previous mark to one bucket and moves the
mark. Nothing between two laps can go missing, so a window's buckets sum to
its length and ``unaccounted_s`` is the check on that rather than a place for
time to hide. All of it is wall time on the algorithm thread, which is what a
slow run is short of -- so a bucket also includes any time that thread spent
waiting for the interpreter lock or for ``SharedState``'s lock while the
interface held it. ``thread_cpu_s`` is the same thread's CPU time over the
window: where it is well under ``window_s``, the run was waiting, not working.

What it costs. A dozen ``perf_counter`` calls and float additions per
iteration, into lists allocated once; the file is touched once per window.
Nothing here draws a random number or looks at one, so a seeded run is the
same run with the log on or off (``MOSAIC_PERF=0`` turns it off entirely).

No Dear PyGui here. The interface reports its own frame and map-redraw times
through ``GUI``, a counter object both threads can reach.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from mosaic.memory import rss_bytes

log = logging.getLogger("mosaic")

WINDOW_SECONDS = 5.0
TRACEMALLOC_SECONDS = 60.0
TRACEMALLOC_TOP = 15

# ── What is timed ────────────────────────────────────────────────────────────
# The three proposal kinds, in the order the run dispatches them. Each has a
# pair of time buckets -- proposals that came back valid, and ones that did
# not -- because the two cost very different amounts: a failed proposal has
# used every attempt it was allowed, and a rising share of them is the usual
# way a run slows down.
MOVES: tuple[str, ...] = ("recom2", "recom3", "flip", "repair")
RECOM2, RECOM3, FLIP, REPAIR = range(4)

# Every other stretch of the loop. `lap` takes one of these indices.
BUCKETS: tuple[str, ...] = (
    "control",        # top of the iteration: stop/pause/reweight, move choice
    "cache_propose",  # compactness_cache.propose
    "score",          # score_plan
    "accept",         # the Metropolis test and the cooling step
    "collinearity",   # penalty vector + DeltaLog.observe
    "apply",          # taking an accepted plan: cache accept, cut-edge filter
    "state_update",   # SharedState.update calls (they take the shared lock)
    "history",        # RunHistory.tick, under the shared lock
    "best",           # best-plan tracking, including its copy of the plan
    "ratchet",        # the Tolerance Ratchet
    "epoch",          # closing a collinearity epoch (writes its CSV row)
    "reanchor",       # re-anchoring the weights
    "log",            # the every-100-iterations log line
    "county_rule",    # the Texas House county rule's tally and ratchet
    "perf",           # this log's own row
)
(CONTROL, CACHE_PROPOSE, SCORE, ACCEPT, COLLINEARITY, APPLY, STATE_UPDATE,
 HISTORY, BEST, RATCHET, EPOCH, REANCHOR, LOG, COUNTY_RULE,
 PERF) = range(len(BUCKETS))

# Counters recom_step_ig_n3 already reports through its `_stats` hook, plus
# which stage a failed proposal stopped at: a stage-1 failure burned one
# stage's attempts, a stage-2 failure both stages'.
N3_STATS: tuple[str, ...] = ("no_third", "fail_stage1", "fail_stage2",
                             "residual_hits", "residual_misses")


def _columns() -> list[str]:
    cols = ["wall_time", "elapsed_s", "window_s", "iteration",
            "iters_in_window", "ips_window", "ips_overall",
            "temperature", "active_tolerance", "flip_p",
            # Texas House county rule; blank when the option is off.
            # rule_rejects counts the window's refusals, like every other
            # count in the row.
            "rule_phase", "rule_V", "rule_cap", "rule_rejects"]
    for m in MOVES:
        cols += [f"{m}_proposed", f"{m}_valid", f"{m}_accepted", f"{m}_s",
                 f"{m}_invalid_s", f"{m}_ms"]
    cols += ["flip_attempts_mean", "flip_attempts_max"]
    # County rule repair moves: attempts (= repair_proposed), the ones that
    # produced a plan, the ones taken, and the violations they removed.
    cols += ["repair_attempts", "repair_V_drop"]
    cols += [f"recom3_{k}" for k in N3_STATS]
    cols += ["score_calls", "score_s", "score_ms", "cache_propose_s"]
    cols += [f"{b}_s" for b in BUCKETS if b not in ("score", "cache_propose")]
    cols += ["unaccounted_s",
             "score", "best_score", "accept_rate", "cut_edges",
             "rss_bytes", "history_n", "history_stride", "history_capacity",
             "cpu_user_s", "cpu_system_s", "thread_cpu_s", "threads",
             "load1", "mem_available_bytes", "swap_used_bytes",
             "gui_frames", "gui_frame_ms", "map_redraws", "map_redraw_ms"]
    return cols


COLUMNS: tuple[str, ...] = tuple(_columns())
# The columns that together account for a window: every bucket, with the
# proposal time of each move. `unaccounted_s` is the window minus their sum.
TIME_COLUMNS: tuple[str, ...] = tuple(
    [f"{m}_s" for m in MOVES] + [f"{b}_s" for b in BUCKETS])


# ── The interface's side ─────────────────────────────────────────────────────

class GuiCounters:
    """Running totals the interface thread adds to and the run thread reads.

    Plain attribute arithmetic, no lock: each side only ever adds to or reads
    whole numbers and floats, and a window's figures being off by one frame
    is not worth a lock taken sixty times a second.
    """

    __slots__ = ("frames", "frame_s", "map_redraws", "map_s", "render")

    def __init__(self) -> None:
        self.frames = 0
        self.frame_s = 0.0
        self.map_redraws = 0
        self.map_s = 0.0
        # "normal" or "light", with the GL renderer; "" when no window set it.
        self.render = ""

    def frame(self, seconds: float) -> None:
        self.frames += 1
        self.frame_s += seconds

    def map_redraw(self, seconds: float) -> None:
        self.map_redraws += 1
        self.map_s += seconds

    def snapshot(self) -> tuple[int, float, int, float]:
        return self.frames, self.frame_s, self.map_redraws, self.map_s


GUI = GuiCounters()


# ── System readings (Linux; blank elsewhere) ─────────────────────────────────

def _system() -> tuple[object, object, object]:
    """(1-minute load average, MemAvailable bytes, swap used bytes)."""
    if not sys.platform.startswith("linux"):
        return "", "", ""
    load = available = swap = ""
    try:
        with open("/proc/loadavg", encoding="ascii") as f:
            load = float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    try:
        fields = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemAvailable", "SwapTotal", "SwapFree"):
                    fields[key] = int(rest.split()[0]) * 1024
        available = fields.get("MemAvailable", "")
        if "SwapTotal" in fields and "SwapFree" in fields:
            swap = fields["SwapTotal"] - fields["SwapFree"]
    except (OSError, ValueError, IndexError):
        pass
    return load, available, swap


def git_commit(start: Path | None = None) -> str | None:
    """The checked-out commit, read from ``.git`` directly, or None.

    No subprocess: a windowed app that shells out to git flashes a console on
    Windows, and a wheel install has no repository to ask about anyway.
    """
    try:
        here = (start or Path(__file__)).resolve()
        for folder in (here, *here.parents):
            git = folder / ".git"
            if not git.is_dir():
                continue
            head = (git / "HEAD").read_text(encoding="ascii").strip()
            if not head.startswith("ref:"):
                return head or None
            ref = head.partition(":")[2].strip()
            loose = git / ref
            if loose.is_file():
                return loose.read_text(encoding="ascii").strip() or None
            packed = git / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="ascii").splitlines():
                    sha, _, name = line.partition(" ")
                    if name.strip() == ref:
                        return sha
            return None
    except (OSError, UnicodeError):
        pass
    return None


def environment() -> dict:
    """The machine half of the sidecar: what the run had to work with."""
    numba_threads: object = os.environ.get("NUMBA_NUM_THREADS")
    try:
        import numba

        numba_threads = int(numba.config.NUMBA_NUM_THREADS)
    except Exception:
        pass
    try:
        from mosaic import __version__ as version
    except Exception:
        version = None
    return {
        "cpu_count": os.cpu_count(),
        "numba_num_threads": numba_threads,
        "mosaic_version": version,
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }


def _num(value) -> object:
    """A CSV cell: blank for a reading that was not available."""
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return ""
        return f"{value:.9g}"
    return value


# ── The log ──────────────────────────────────────────────────────────────────

class PerfLog:
    """Timings and counts for one run, written a window at a time.

    The run thread owns it. Between rows it only adds to preallocated lists;
    ``row`` turns the window into a CSV line and starts the next one.
    """

    enabled = True

    def __init__(self, path, meta: dict | None = None,
                 window: float | None = None, clock=time.perf_counter):
        self.path = Path(path)
        self.meta = dict(meta or {})
        self.window = float(WINDOW_SECONDS if window is None else window)
        self._clock = clock
        self._file = None
        self._writer = None
        self._trace_path: Path | None = None
        self._trace_started = False
        self._trace_at = 0.0
        # Handed to the move code as its `_stats` hook; read back after each
        # proposal. Counts only -- neither is ever consulted by a move.
        self.flip_stats: dict | None = {"attempts": 0}
        self.n3_stats: dict | None = dict.fromkeys(N3_STATS, 0)
        self._reset_window()
        self._mark = self._window_start = clock()
        self._elapsed = 0.0
        self._iteration_at_window = 0
        self._cpu = os.times()
        self._thread_cpu = time.thread_time()
        self._gui = GUI.snapshot()
        self._n3_seen = dict.fromkeys(N3_STATS, 0)
        self._rule_rejects = 0

    def _reset_window(self) -> None:
        self._buckets = [0.0] * len(BUCKETS)
        self._move_s = [0.0] * len(MOVES)          # all proposals
        self._move_invalid_s = [0.0] * len(MOVES)  # the ones that failed
        self._proposed = [0] * len(MOVES)
        self._valid = [0] * len(MOVES)
        self._accepted = [0] * len(MOVES)
        self._score_calls = 0
        self._flip_attempts = 0
        self._flip_attempts_max = 0
        self._repair_v_drop = 0

    # ── Opening ──────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Create the CSV and its sidecar. Raises OSError if it cannot."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._file.flush()
        sidecar = self.path.with_suffix(".json")
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump({**self.meta, "csv": str(self.path),
                       "window_seconds": self.window,
                       "started": datetime.now().isoformat(timespec="seconds")},
                      f, indent=2, default=str)
        if os.environ.get("MOSAIC_TRACEMALLOC") == "1":
            self._start_tracemalloc()
        # The clock starts when the loop is about to, not when the object was
        # built: opening the files is not part of the first window.
        self.resume()

    def _start_tracemalloc(self) -> None:
        import tracemalloc

        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._trace_started = True
        stem = self.path.name.removesuffix("_perf.csv")
        self._trace_path = self.path.with_name(f"{stem}_tracemalloc.txt")
        self._trace_at = self._clock()
        log.info("Tracing allocations (MOSAIC_TRACEMALLOC=1) to %s. This "
                 "slows the run; the timings in the perf log include it.",
                 self._trace_path)

    # ── Per iteration: timings and counts only ───────────────────────────────

    def lap(self, bucket: int) -> None:
        """Charge the time since the last mark to ``bucket``."""
        now = self._clock()
        self._buckets[bucket] += now - self._mark
        self._mark = now

    def proposed(self, move: int, valid: bool) -> None:
        """A proposal call just returned: charge its time and count it."""
        now = self._clock()
        dt = now - self._mark
        self._mark = now
        self._move_s[move] += dt
        self._proposed[move] += 1
        if valid:
            self._valid[move] += 1
        else:
            self._move_invalid_s[move] += dt
        if move == FLIP:
            used = self.flip_stats["attempts"]
            self._flip_attempts += used
            if used > self._flip_attempts_max:
                self._flip_attempts_max = used

    def scored(self) -> None:
        """score_plan just returned."""
        now = self._clock()
        self._buckets[SCORE] += now - self._mark
        self._mark = now
        self._score_calls += 1

    def accepted(self, move: int) -> None:
        self._accepted[move] += 1

    def repaired(self, v_drop: int) -> None:
        """An accepted repair removed ``v_drop`` violations."""
        self._repair_v_drop += int(v_drop)

    def due(self) -> bool:
        """Whether the window has run its length, as of the last mark."""
        return self._mark - self._window_start >= self.window

    # ── Per window ───────────────────────────────────────────────────────────

    def row(self, *, iteration: int = 0, temperature=None,
            active_tolerance=None, flip_p=None, score=None, best_score=None,
            accept_rate=None, cut_edges=None, history=None,
            rule_phase=None, rule_V=None, rule_cap=None,
            rule_rejects=None) -> None:
        """Close the window with one CSV row and start the next.

        The gauges are whatever the run can say about itself right now;
        any it leaves out is a blank cell. ``history`` is the run's
        ``RunHistory``, read for its size.
        """
        if self._writer is None:
            return
        # Whatever ran since the last lap belongs to this window too, so the
        # window ends exactly where its buckets do.
        self.lap(CONTROL)
        window_s = self._mark - self._window_start
        self._elapsed += window_s
        iters = iteration - self._iteration_at_window
        accounted = sum(self._move_s) + sum(self._buckets)

        cells: dict[str, object] = {
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": self._elapsed,
            "window_s": window_s,
            "iteration": iteration,
            "iters_in_window": iters,
            "ips_window": iters / window_s if window_s > 0 else "",
            "ips_overall": (iteration / self._elapsed
                            if self._elapsed > 0 else ""),
            "temperature": temperature,
            "active_tolerance": active_tolerance,
            "flip_p": flip_p,
            "rule_phase": rule_phase,
            "rule_V": rule_V,
            "rule_cap": rule_cap,
            "rule_rejects": (None if rule_rejects is None
                             else rule_rejects - self._rule_rejects),
            "score_calls": self._score_calls,
            "score_s": self._buckets[SCORE],
            "score_ms": (self._buckets[SCORE] / self._score_calls * 1000.0
                         if self._score_calls else ""),
            "cache_propose_s": self._buckets[CACHE_PROPOSE],
            "unaccounted_s": window_s - accounted,
            "score": score,
            "best_score": best_score,
            "accept_rate": accept_rate,
            "cut_edges": cut_edges,
            "rss_bytes": rss_bytes(),
            "threads": threading.active_count(),
        }
        if rule_rejects is not None:
            self._rule_rejects = rule_rejects
        for i, m in enumerate(MOVES):
            n = self._proposed[i]
            cells[f"{m}_proposed"] = n
            cells[f"{m}_valid"] = self._valid[i]
            cells[f"{m}_accepted"] = self._accepted[i]
            cells[f"{m}_s"] = self._move_s[i]
            cells[f"{m}_invalid_s"] = self._move_invalid_s[i]
            cells[f"{m}_ms"] = self._move_s[i] / n * 1000.0 if n else ""
        flips = self._proposed[FLIP]
        cells["flip_attempts_mean"] = (self._flip_attempts / flips
                                       if flips else "")
        cells["flip_attempts_max"] = self._flip_attempts_max if flips else ""
        cells["repair_attempts"] = self._proposed[REPAIR]
        cells["repair_V_drop"] = self._repair_v_drop
        for key in N3_STATS:
            total = self.n3_stats.get(key, 0)
            cells[f"recom3_{key}"] = total - self._n3_seen[key]
            self._n3_seen[key] = total
        for i, b in enumerate(BUCKETS):
            if b not in ("score", "cache_propose"):
                cells[f"{b}_s"] = self._buckets[i]
        if history is not None:
            cells["history_n"] = history.n
            cells["history_stride"] = history.stride
            cells["history_capacity"] = history.capacity

        cpu = os.times()
        cells["cpu_user_s"] = cpu.user - self._cpu.user
        cells["cpu_system_s"] = cpu.system - self._cpu.system
        self._cpu = cpu
        thread_cpu = time.thread_time()
        cells["thread_cpu_s"] = thread_cpu - self._thread_cpu
        self._thread_cpu = thread_cpu
        (cells["load1"], cells["mem_available_bytes"],
         cells["swap_used_bytes"]) = _system()

        gui = GUI.snapshot()
        frames = gui[0] - self._gui[0]
        redraws = gui[2] - self._gui[2]
        cells["gui_frames"] = frames
        cells["gui_frame_ms"] = ((gui[1] - self._gui[1]) / frames * 1000.0
                                 if frames else "")
        cells["map_redraws"] = redraws
        cells["map_redraw_ms"] = ((gui[3] - self._gui[3]) / redraws * 1000.0
                                  if redraws else "")
        self._gui = gui

        self._writer.writerow([_num(cells.get(c)) for c in COLUMNS])
        self._file.flush()
        if (self._trace_path is not None
                and self._mark - self._trace_at >= TRACEMALLOC_SECONDS):
            self._write_tracemalloc(iteration)
            self._trace_at = self._mark

        self._reset_window()
        self._iteration_at_window = iteration
        self._window_start = self._mark
        # The row's own cost is the next window's first entry, under its own
        # name, so the log cannot hide what it costs.
        self.lap(PERF)

    def _write_tracemalloc(self, iteration: int) -> None:
        import tracemalloc

        try:
            top = tracemalloc.take_snapshot().statistics("lineno")
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(f"=== {datetime.now().isoformat(timespec='seconds')} "
                        f"iteration {iteration} "
                        f"elapsed {self._elapsed:.0f}s ===\n")
                for stat in top[:TRACEMALLOC_TOP]:
                    f.write(f"{stat.size / 1048576:10.2f} MB "
                            f"{stat.count:>9} blocks  {stat.traceback}\n")
                f.write("\n")
        except Exception as exc:        # a diagnostic must not end the run
            log.debug("tracemalloc snapshot failed: %s", exc)

    def resume(self) -> None:
        """Start the window clock again after a pause, so the time spent
        paused is in no window and no bucket."""
        self._mark = self._window_start = self._clock()
        self._cpu = os.times()
        self._thread_cpu = time.thread_time()
        self._gui = GUI.snapshot()

    def close(self, **gauges) -> None:
        """A final row for whatever has run since the last one, then done."""
        if self._writer is None:
            return
        try:
            self.row(**gauges)
        finally:
            self._file.close()
            self._file = self._writer = None
            if self._trace_started:
                import tracemalloc

                tracemalloc.stop()
                self._trace_started = False


class NullPerfLog:
    """The log when it is off, or could not be created: every call a no-op.

    The move code gets no ``_stats`` hook from it, so a run with the log off
    calls the moves exactly as it did before the log existed.
    """

    enabled = False
    path = None
    flip_stats = None
    n3_stats = None

    def lap(self, bucket: int) -> None: ...
    def proposed(self, move: int, valid: bool) -> None: ...
    def scored(self) -> None: ...
    def accepted(self, move: int) -> None: ...
    def repaired(self, v_drop: int) -> None: ...
    def due(self) -> bool: return False
    def row(self, **gauges) -> None: ...
    def resume(self) -> None: ...
    def close(self, **gauges) -> None: ...


NULL = NullPerfLog()


def is_enabled() -> bool:
    """On unless ``MOSAIC_PERF=0``."""
    return os.environ.get("MOSAIC_PERF", "1").strip() != "0"


def open_perf_log(folder, stamp: str, meta: dict | None = None,
                  window: float | None = None):
    """The run's perf log, or the no-op one.

    ``<folder>/<stamp>_perf.csv``, the stamp being the one the run's other
    logs carry. A file that cannot be created is not worth a failed run: it
    is logged as a warning and the run carries on without a perf log.
    """
    if not is_enabled():
        return NULL
    perf = PerfLog(Path(folder) / f"{stamp}_perf.csv", meta, window)
    try:
        perf.open()
    except OSError as exc:
        log.warning("Could not write the performance log to %s: %s",
                    perf.path, exc)
        return NULL
    return perf
