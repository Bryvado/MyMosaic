"""Read a run's performance log and say, in plain text, where the time went.

    python -m mosaic.perf_report [--nth N] [--dir FOLDER]

Finds the Nth most recent ``*_perf.csv`` in ``output/run_logs`` (the newest
by default) and prints a report: the run's settings, a dozen windows across
the run, each part of the loop's share of the time overall and in the first
and last tenth of the run, and a plain sentence for anything that changed by
more than five times between those two tenths.

Standard library only and no interface imports, so it runs over SSH with no
display -- including against a run that is still going, since the log is
flushed a row at a time. The last line is always ``PATH <absolute csv path>``
so a script can fetch the file the report was made from.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

MOVES = ("recom2", "recom3", "flip", "repair")
# Every column that is a share of a window's time, with the words the report
# uses for it. Kept here rather than imported so this module needs nothing
# from the rest of the package but the output folder.
TIME_LABELS = (
    ("recom2_s", "recom2 proposals"),
    ("recom3_s", "recom3 proposals"),
    ("flip_s", "flip proposals"),
    ("score_s", "scoring (score_plan)"),
    ("cache_propose_s", "compactness cache"),
    ("control_s", "loop control"),
    ("accept_s", "acceptance test"),
    ("collinearity_s", "collinearity log"),
    ("apply_s", "taking accepted plans"),
    ("state_update_s", "state.update"),
    ("history_s", "history recording"),
    ("best_s", "best-plan tracking"),
    ("ratchet_s", "tolerance ratchet"),
    ("epoch_s", "epoch close"),
    ("reanchor_s", "re-anchoring"),
    ("log_s", "log lines"),
    ("perf_s", "this perf log"),
    ("unaccounted_s", "unaccounted"),
)
TABLE_ROWS = 12
FLAG_FACTOR = 5.0


# ── Reading ──────────────────────────────────────────────────────────────────

def find_log(folder: Path, nth: int = 1) -> Path:
    """The Nth most recent perf log in ``folder`` (1 = newest)."""
    logs = sorted(folder.glob("*_perf.csv"),
                  key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    if not logs:
        raise FileNotFoundError(f"no *_perf.csv in {folder}")
    if not 1 <= nth <= len(logs):
        raise FileNotFoundError(
            f"asked for log {nth}, but {folder} holds {len(logs)}")
    return logs[nth - 1]


def _f(row: dict, key: str) -> float | None:
    """One cell as a number; None for a blank, missing or half-written one."""
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_rows(path: Path) -> list[dict]:
    """The log's rows. A live run may be mid-write, so a last line that is
    short of its columns is dropped rather than read as blanks."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row for row in reader
                if None not in row.values() and _f(row, "window_s")]


def read_meta(path: Path) -> dict:
    try:
        with open(path.with_suffix(".json"), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# ── Summing a stretch of the run ─────────────────────────────────────────────

def _total(rows: list[dict], key: str) -> float:
    return sum(_f(r, key) or 0.0 for r in rows)


def _mean(rows: list[dict], key: str) -> float | None:
    values = [v for v in (_f(r, key) for r in rows) if v is not None]
    return sum(values) / len(values) if values else None


def _ratio(num: float, den: float, scale: float = 1.0) -> float | None:
    return num / den * scale if den > 0 else None


def summarize(rows: list[dict]) -> dict:
    """One stretch of the run as rates and shares, summed before dividing so
    a window with three proposals does not weigh what one with three thousand
    does."""
    wall = _total(rows, "window_s")
    out: dict[str, float | None] = {
        "wall": wall,
        "ips": _ratio(_total(rows, "iters_in_window"), wall),
        "score_ms": _ratio(_total(rows, "score_s"),
                           _total(rows, "score_calls"), 1000.0),
        "rss": _mean(rows, "rss_bytes"),
        "cut_edges": _mean(rows, "cut_edges"),
        "tolerance": _mean(rows, "active_tolerance"),
        "temperature": _mean(rows, "temperature"),
        "flip_attempts": None,
        "flip_attempts_max": None,
        "busy": _ratio(_total(rows, "thread_cpu_s"), wall, 100.0),
        "gui_frame_ms": _ratio(
            sum((_f(r, "gui_frame_ms") or 0.0) * (_f(r, "gui_frames") or 0.0)
                for r in rows), _total(rows, "gui_frames")),
        "map_redraw_ms": _ratio(
            sum((_f(r, "map_redraw_ms") or 0.0) * (_f(r, "map_redraws") or 0.0)
                for r in rows), _total(rows, "map_redraws")),
    }
    for m in MOVES:
        proposed = _total(rows, f"{m}_proposed")
        out[f"{m}_proposed"] = proposed
        out[f"{m}_ms"] = _ratio(_total(rows, f"{m}_s"), proposed, 1000.0)
        out[f"{m}_valid"] = _ratio(_total(rows, f"{m}_valid"), proposed, 100.0)
    flips = _total(rows, "flip_proposed")
    out["flip_attempts"] = _ratio(
        sum((_f(r, "flip_attempts_mean") or 0.0)
            * (_f(r, "flip_proposed") or 0.0) for r in rows), flips)
    maxima = [v for v in (_f(r, "flip_attempts_max") for r in rows)
              if v is not None]
    out["flip_attempts_max"] = max(maxima) if maxima else None
    n3 = _total(rows, "recom3_proposed")
    for key in ("no_third", "fail_stage1", "fail_stage2"):
        out[f"recom3_{key}"] = _ratio(_total(rows, f"recom3_{key}"), n3, 100.0)
    for key, _label in TIME_LABELS:
        out[f"share:{key}"] = _ratio(_total(rows, key), wall, 100.0)
    return out


def tenths(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """The first and last tenth of the run, by rows; at least one row each."""
    n = max(1, len(rows) // 10)
    return rows[:n], rows[-n:]


# ── Formatting ───────────────────────────────────────────────────────────────

def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000.0:
        return f"{value / 1000.0:.1f} s"
    if value >= 10.0:
        return f"{value:.0f} ms"
    return f"{value:.2f} ms"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}%"


def _bytes(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1 << 30:
        return f"{value / (1 << 30):.1f} GB"
    return f"{value / (1 << 20):.0f} MB"


def _plain(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}"


def settings_line(meta: dict) -> str:
    if not meta:
        return "settings: (no sidecar found)"
    ann = meta.get("annealing") or {}
    scores = meta.get("scores") or {}
    parts = [
        Path(str(meta.get("shapefile") or "?")).name,
        f"{meta.get('precincts', '?')} precincts",
        f"{meta.get('counties', '?')} counties",
        f"{meta.get('districts', '?')} districts",
        f"tol {float(meta['pop_tolerance']) * 100:g}%"
        if isinstance(meta.get("pop_tolerance"), (int, float)) else "tol ?",
        f"ratchet {meta.get('tolerance_ratchet_mode', '?')}",
        f"county bias {meta.get('county_bias', '?')}",
        ("flips on" if meta.get("flip_enabled") else "flips off"),
        (f"n=3 {float(meta.get('n3_probability') or 0) * 100:g}%"
         if meta.get("n3_enabled") else "n=3 off"),
        ("annealing " + str(ann.get("cooling_mode", "on")).lower()
         if ann.get("enabled") else "annealing off"),
        f"{meta.get('max_iterations', '?')} iterations",
        f"seed {meta.get('seed')}",
        "scores " + (", ".join(f"{k}={v:g}" for k, v in scores.items())
                     or "none"),
        f"{meta.get('cpu_count', '?')} CPUs",
        f"numba threads {meta.get('numba_num_threads', '?')}",
        f"mosaic {meta.get('mosaic_version', '?')}",
        f"commit {str(meta.get('git_commit') or '?')[:10]}",
    ]
    return "settings: " + "; ".join(parts)


def window_table(rows: list[dict]) -> list[str]:
    """About a dozen windows, evenly spaced, the last one always among them."""
    n = len(rows)
    count = min(TABLE_ROWS, n)
    picks = sorted({round(i * (n - 1) / max(1, count - 1))
                    for i in range(count)})
    head = (f"{'elapsed':>8} {'iter':>10} {'ips':>8} "
            f"{'valid% r2/r3/fl':>16} {'ms r2':>9} {'ms r3':>9} {'ms flip':>9} "
            f"{'score':>9} {'flip att':>9} {'tol%':>6} {'temp':>9} {'RSS':>8}")
    lines = [head, "-" * len(head)]
    for i in picks:
        r = rows[i]
        valid = "/".join(
            _pct(_ratio(_f(r, f"{m}_valid") or 0.0,
                        _f(r, f"{m}_proposed") or 0.0, 100.0)).rstrip("%")
            for m in MOVES)
        attempts = _f(r, "flip_attempts_mean")
        top = _f(r, "flip_attempts_max")
        att = ("-" if attempts is None
               else f"{attempts:.0f}/{top:.0f}" if top is not None
               else f"{attempts:.0f}")
        tol = _f(r, "active_tolerance")
        lines.append(
            f"{_clock(_f(r, 'elapsed_s')):>8} "
            f"{int(_f(r, 'iteration') or 0):>10,} "
            f"{_plain(_f(r, 'ips_window')):>8} {valid:>16} "
            f"{_ms(_f(r, 'recom2_ms')):>9} {_ms(_f(r, 'recom3_ms')):>9} "
            f"{_ms(_f(r, 'flip_ms')):>9} {_ms(_f(r, 'score_ms')):>9} "
            f"{att:>9} "
            f"{'-' if tol is None else format(tol * 100, '.2f'):>6} "
            f"{_plain(_f(r, 'temperature'), 3):>9} "
            f"{_bytes(_f(r, 'rss_bytes')):>8}")
    lines.append("flip att = mean/max picks per flip proposal (cap 100). A "
                 "proposal that is not valid used every attempt it had: 100 "
                 "trees for recom2, 20 per stage for recom3, 100 picks for "
                 "a flip.")
    return lines


def time_table(whole: dict, first: dict, last: dict) -> list[str]:
    head = f"{'':<24} {'whole run':>10} {'first 10%':>10} {'last 10%':>10}"
    lines = [head, "-" * len(head)]
    ordered = sorted(TIME_LABELS,
                     key=lambda kv: -(whole.get(f"share:{kv[0]}") or 0.0))
    for key, label in ordered:
        shares = [s.get(f"share:{key}") for s in (whole, first, last)]
        if all((v or 0.0) < 0.05 for v in shares):
            continue                    # nothing to say about it
        lines.append(f"{label:<24} "
                     + " ".join(f"{_plain(v):>9}%" for v in shares))
    lines.append(f"{'iterations per second':<24} "
                 + " ".join(f"{_plain(s.get('ips')):>10}"
                            for s in (whole, first, last)))
    lines.append(f"{'run thread on CPU':<24} "
                 + " ".join(f"{_plain(s.get('busy')):>9}%"
                            for s in (whole, first, last)))
    return lines


# (key in a summary, how to say it, formatter, ignore when both are below).
_FLAGGED = (
    ("ips", "iterations per second", _plain, 0.0),
    *((f"{m}_ms", f"{m} proposals", _ms, 0.01) for m in MOVES),
    *((f"{m}_valid", f"valid {m} proposals", _pct, 1.0) for m in MOVES),
    ("score_ms", "score_plan", _ms, 0.01),
    ("flip_attempts", "picks per flip proposal", _plain, 0.0),
    ("recom3_fail_stage1", "recom3 failing at stage 1", _pct, 1.0),
    ("recom3_fail_stage2", "recom3 failing at stage 2", _pct, 1.0),
    ("rss", "RSS", _bytes, 0.0),
    ("cut_edges", "cut edges", _plain, 0.0),
    ("busy", "run thread on CPU", _pct, 1.0),
    ("gui_frame_ms", "interface frame", _ms, 0.01),
    ("map_redraw_ms", "map redraw", _ms, 0.01),
    *((f"share:{key}", f"share of time in {label}", _pct, 1.0)
      for key, label in TIME_LABELS),
)


def flags(first: dict, last: dict, factor: float = FLAG_FACTOR) -> list[str]:
    """One line for each reading that moved by more than ``factor`` times
    between the first and last tenth of the run."""
    out = []
    for key, label, fmt, floor in _FLAGGED:
        a, b = first.get(key), last.get(key)
        if a is None or b is None:
            continue
        lo, hi = min(a, b), max(a, b)
        if hi <= floor or hi <= 0.0:
            continue
        if lo <= 0.0 or hi / lo > factor:
            times = "" if lo <= 0.0 else f"  ({hi / lo:.0f}x)"
            out.append(f"{label}: {fmt(a)} -> {fmt(b)}{times}")
    return out


def build_report(path: Path) -> str:
    rows = read_rows(path)
    meta = read_meta(path)
    lines = [f"Mosaic performance report: {path.name}", settings_line(meta), ""]
    if not rows:
        lines += ["The log has no complete rows yet.", "",
                  f"PATH {path.resolve()}"]
        return "\n".join(lines)

    whole = summarize(rows)
    head, tail = tenths(rows)
    first, last = summarize(head), summarize(tail)
    final = rows[-1]
    lines += [
        f"{len(rows)} windows over {_clock(_f(final, 'elapsed_s'))} of run "
        f"time, to iteration {int(_f(final, 'iteration') or 0):,} "
        f"({_plain(whole['ips'])} iterations per second overall).",
        "",
        "ACROSS THE RUN",
        *window_table(rows),
        "",
        "WHERE THE TIME WENT (share of run time)",
        *time_table(whole, first, last),
        "",
        f"CHANGED MORE THAN {FLAG_FACTOR:g}x, first 10% -> last 10%",
    ]
    found = flags(first, last)
    lines += found or ["nothing: the last tenth of the run looks like the "
                       "first."]
    lines += ["", f"PATH {path.resolve()}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mosaic.perf_report",
        description="Summarize a Mosaic run's performance log.")
    parser.add_argument("--nth", type=int, default=1,
                        help="which log, counting back from the newest "
                             "(default 1)")
    parser.add_argument("--dir", type=Path, default=None,
                        help="folder to look in (default: output/run_logs)")
    args = parser.parse_args(argv)
    folder = args.dir
    if folder is None:
        from mosaic.paths import output_dir

        folder = output_dir() / "run_logs"
    try:
        path = find_log(folder, args.nth)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"perf_report: {exc}", file=sys.stderr)
        return 1
    print(build_report(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
