"""The performance log: is it well formed, is it honest, and is it inert?

``mosaic.perf`` times the run loop in buckets and writes one CSV row per
window; ``mosaic.perf_report`` reads the file back as plain text. Three things
matter and each has a test here: a window's buckets add up to the window, a
seeded run is the same run with the log on or off, and the report can be
read by a script (its last line is the path).

No display anywhere. The run tests use the bundled North Carolina sample.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from mosaic import perf as PF
from mosaic import perf_report as PR
from mosaic.gui.state import AlgorithmStatus
from mosaic.recom.annealing import AnnealingConfig
from mosaic.scoring.score import ScoreConfig

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


class Clock:
    """A clock the test moves by hand, so every duration is known exactly."""

    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += seconds


def _rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bucket_sum(row: dict) -> float:
    return sum(float(row[c]) for c in PF.TIME_COLUMNS)


def _fed(tmp_path, clock, windows=2):
    """A log fed a known pattern: per iteration 2 ms proposing, 1 ms scoring,
    0.5 ms in the acceptance test."""
    perf = PF.PerfLog(tmp_path / "t_perf.csv", {"districts": 3}, window=1.0,
                      clock=clock)
    perf.open()
    iteration = 0
    for _ in range(windows):
        while not perf.due():
            iteration += 1
            clock.tick(0.0001)
            perf.lap(PF.CONTROL)
            clock.tick(0.002)
            move = PF.FLIP if iteration % 4 == 0 else PF.RECOM2
            if move == PF.FLIP:
                perf.flip_stats["attempts"] = 7 if iteration % 8 else 100
            valid = iteration % 5 != 0
            perf.proposed(move, valid)
            if not valid:
                continue
            clock.tick(0.001)
            perf.scored()
            clock.tick(0.0005)
            perf.lap(PF.ACCEPT)
            perf.accepted(move)
        perf.row(iteration=iteration, temperature=1.5, active_tolerance=0.045,
                 flip_p=0.25, score=10.0, best_score=9.0, accept_rate=0.5,
                 cut_edges=400)
    return perf, iteration


# ── The rows ─────────────────────────────────────────────────────────────────

def test_rows_are_well_formed(tmp_path):
    clock = Clock()
    perf, iteration = _fed(tmp_path, clock)
    perf.close(iteration=iteration)

    with open(tmp_path / "t_perf.csv", newline="", encoding="utf-8") as f:
        raw = list(csv.reader(f))
    assert tuple(raw[0]) == PF.COLUMNS
    assert len(set(PF.COLUMNS)) == len(PF.COLUMNS)
    assert all(len(line) == len(PF.COLUMNS) for line in raw)
    rows = _rows(tmp_path / "t_perf.csv")
    assert len(rows) == 3                      # two windows and the final row
    first = rows[0]
    assert float(first["window_s"]) >= 1.0
    assert int(first["iteration"]) == int(first["iters_in_window"])
    assert float(first["ips_window"]) == pytest.approx(
        int(first["iters_in_window"]) / float(first["window_s"]))
    assert float(first["temperature"]) == 1.5
    assert float(first["active_tolerance"]) == 0.045
    assert int(first["cut_edges"]) == 400
    # Counts: every proposal is one of the three moves, valid or not.
    proposed = sum(int(first[f"{m}_proposed"]) for m in PF.MOVES)
    valid = sum(int(first[f"{m}_valid"]) for m in PF.MOVES)
    assert proposed == int(first["iters_in_window"])
    assert int(first["score_calls"]) == valid
    assert sum(int(first[f"{m}_accepted"]) for m in PF.MOVES) == valid
    assert 0 < valid < proposed
    # Means are seconds over calls, in milliseconds.
    assert float(first["recom2_ms"]) == pytest.approx(2.0)
    assert float(first["score_ms"]) == pytest.approx(1.0)
    # The time of the proposals that failed is kept apart.
    invalid = int(first["recom2_proposed"]) - int(first["recom2_valid"])
    assert float(first["recom2_invalid_s"]) == pytest.approx(invalid * 0.002)
    # Flip attempts, as the flip code reported them.
    assert float(first["flip_attempts_max"]) == 100
    assert 7 < float(first["flip_attempts_mean"]) < 100
    # This process could be measured.
    assert int(first["rss_bytes"]) > 0
    assert int(first["threads"]) >= 1


def test_the_buckets_sum_to_the_window(tmp_path):
    """The whole point of timing by laps: nothing between two laps can go
    missing, so the named buckets are the window and `unaccounted_s` is the
    check on that rather than a place for time to hide."""
    clock = Clock()
    perf, iteration = _fed(tmp_path, clock, windows=3)
    clock.tick(0.123)                          # a stretch nothing lapped
    perf.close(iteration=iteration)
    rows = _rows(tmp_path / "t_perf.csv")
    assert len(rows) == 4
    for row in rows:
        window = float(row["window_s"])
        assert window > 0
        assert _bucket_sum(row) == pytest.approx(window, abs=1e-5)
        assert abs(float(row["unaccounted_s"])) < 1e-5
    # Elapsed is the windows laid end to end.
    assert float(rows[-1]["elapsed_s"]) == pytest.approx(
        sum(float(r["window_s"]) for r in rows), abs=1e-5)
    # The stretch nothing lapped still landed in a bucket of the last row.
    assert float(rows[-1]["window_s"]) == pytest.approx(0.123, abs=1e-5)


def test_paused_time_is_in_no_window(tmp_path):
    clock = Clock()
    perf = PF.PerfLog(tmp_path / "p_perf.csv", window=1.0, clock=clock)
    perf.open()
    clock.tick(0.4)
    perf.lap(PF.SCORE)
    perf.row(iteration=10)                     # the run pauses here
    clock.tick(3600.0)                         # ... for an hour
    perf.resume()
    clock.tick(0.2)
    perf.lap(PF.SCORE)
    perf.close(iteration=20)
    rows = _rows(tmp_path / "p_perf.csv")
    assert [float(r["window_s"]) for r in rows] == pytest.approx([0.4, 0.2])
    assert float(rows[-1]["elapsed_s"]) == pytest.approx(0.6)
    assert float(rows[-1]["ips_overall"]) == pytest.approx(20 / 0.6)


def test_the_sidecar_carries_the_settings(tmp_path):
    perf = PF.open_perf_log(tmp_path / "run_logs", "20260101_000000",
                            {"districts": 150, "scores": {"cut_edges": 1.0},
                             **PF.environment()})
    assert perf.enabled
    perf.close(iteration=0)
    assert perf.path == tmp_path / "run_logs" / "20260101_000000_perf.csv"
    meta = json.loads(perf.path.with_suffix(".json").read_text())
    assert meta["districts"] == 150
    assert meta["scores"] == {"cut_edges": 1.0}
    assert meta["cpu_count"] >= 1
    assert "numba_num_threads" in meta and "mosaic_version" in meta
    assert "git_commit" in meta
    assert meta["csv"] == str(perf.path)


def test_the_row_is_on_disk_before_the_run_ends(tmp_path):
    """Flushed per row, so the file can be read while the run is going."""
    clock = Clock()
    perf, _iteration = _fed(tmp_path, clock, windows=1)
    assert len(_rows(tmp_path / "t_perf.csv")) == 1      # not yet closed
    perf.close()


# ── Off, and failing to open ─────────────────────────────────────────────────

def test_mosaic_perf_0_turns_it_off_entirely(tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_PERF", "0")
    perf = PF.open_perf_log(tmp_path / "run_logs", "s")
    assert perf is PF.NULL and not perf.enabled
    assert not (tmp_path / "run_logs").exists()
    # The moves get no hook from it, so they are called as they always were.
    assert perf.flip_stats is None and perf.n3_stats is None
    perf.lap(PF.SCORE)
    perf.proposed(PF.FLIP, True)
    perf.scored()
    perf.accepted(PF.FLIP)
    assert perf.due() is False
    perf.row(iteration=1)
    perf.resume()
    perf.close(iteration=1)


def test_a_log_that_cannot_be_created_is_a_warning_not_a_failure(
        tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("MOSAIC_PERF", raising=False)
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("a file where the folder should be")
    with caplog.at_level(logging.WARNING, logger="mosaic"):
        perf = PF.open_perf_log(blocker / "run_logs", "s")
    assert perf is PF.NULL
    assert [r for r in caplog.records if "performance log" in r.message]


def test_the_gui_counters_reach_the_row(tmp_path):
    clock = Clock()
    perf = PF.PerfLog(tmp_path / "g_perf.csv", window=1.0, clock=clock)
    perf.open()
    PF.GUI.frame(0.010)
    PF.GUI.frame(0.030)
    PF.GUI.map_redraw(0.500)
    clock.tick(1.0)
    perf.close(iteration=1)
    row = _rows(tmp_path / "g_perf.csv")[0]
    assert int(row["gui_frames"]) == 2
    assert float(row["gui_frame_ms"]) == pytest.approx(20.0)
    assert int(row["map_redraws"]) == 1
    assert float(row["map_redraw_ms"]) == pytest.approx(500.0)


def test_tracemalloc_mode_writes_the_top_sites(tmp_path, monkeypatch):
    import tracemalloc

    monkeypatch.setenv("MOSAIC_TRACEMALLOC", "1")
    clock = Clock()
    perf = PF.PerfLog(tmp_path / "x_perf.csv", window=1.0, clock=clock)
    perf.open()
    try:
        assert tracemalloc.is_tracing()
        keep = [bytearray(4096) for _ in range(200)]
        clock.tick(PF.TRACEMALLOC_SECONDS + 1.0)
        perf.row(iteration=5)
    finally:
        perf.close(iteration=5)
    assert not tracemalloc.is_tracing()
    text = (tmp_path / "x_tracemalloc.txt").read_text()
    assert "iteration 5" in text and " MB " in text
    assert len(keep) == 200


# ── A real run ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def runner():
    pytest.importorskip("geopandas")
    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    state = SharedState()
    algo = AlgorithmRunner(state)
    inspection = inspect_shapefile(str(SHAPEFILE))
    config = ShapefileConfig(
        pop_col=inspection.hint_pop_col, id_col=inspection.hint_id_col,
        county_col=inspection.hint_county_col,
        elections=[inspection.hint_election] if inspection.hint_election else [],
        demographics=inspection.hint_race)
    assert algo.complete_load(inspection, config), state.error_message
    return algo


def _run(runner, iterations=1500):
    """A short seeded run with every move on, so every hook is exercised."""
    state = runner.state
    state.reset_run()
    state.update(
        num_districts=14, pop_tolerance=0.045, max_iterations=iterations,
        seed=5, shapefile_path=str(SHAPEFILE),
        score_config=ScoreConfig(weight_holistic_compactness=50.0,
                                 weight_holistic_splitting=25.0),
        annealing_config=AnnealingConfig(enabled=True),
        tolerance_ratchet_mode="standard", tree_mode="compiled",
        county_bias_enabled=True, county_bias=15.0,
        n3_probability=0.25, n3_max_attempts_per_stage=20,
        flip_enabled=True, flip_midpoint=0.3,
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    return (state.current_assignment.copy(), state.best_assignment.copy(),
            state.current_score, state.best_score, state.best_iteration)


def test_a_seeded_run_is_the_same_run_with_the_log_on_or_off(
        runner, tmp_path, monkeypatch):
    """Timing and counting only: no random draw is added, removed or moved,
    so the plan a seed produces cannot depend on whether it was watched."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    logs = tmp_path / "output" / "run_logs"

    monkeypatch.setenv("MOSAIC_PERF", "0")
    off = _run(runner)
    assert not list(logs.glob("*_perf.csv"))

    monkeypatch.setenv("MOSAIC_PERF", "1")
    on = _run(runner)
    assert len(list(logs.glob("*_perf.csv"))) == 1

    assert np.array_equal(off[0], on[0]), "the final plan changed"
    assert np.array_equal(off[1], on[1]), "the best plan changed"
    assert off[2:] == on[2:]


def test_a_run_writes_its_log_and_closes_it(runner, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MOSAIC_PERF", raising=False)       # on by default
    monkeypatch.setattr(PF, "WINDOW_SECONDS", 0.2)
    _run(runner, iterations=3000)

    logs = tmp_path / "output" / "run_logs"
    (path,) = logs.glob("*_perf.csv")
    # The run's logs share one stamp.
    stamp = path.name.removesuffix("_perf.csv")
    assert (logs / f"{stamp}_collinearity.csv").is_file()
    meta = json.loads((logs / f"{stamp}_perf.json").read_text())
    assert meta["precincts"] == 2666 and meta["counties"] == 100
    assert meta["districts"] == 14 and meta["pop_tolerance"] == 0.045
    assert meta["county_bias"] == 15.0 and meta["flip_enabled"] is True
    assert meta["n3_enabled"] is True and meta["max_iterations"] == 3000
    assert meta["tolerance_ratchet_mode"] == "standard"
    assert meta["annealing"]["enabled"] is True
    assert meta["scores"]["holistic_compactness"] == 50.0
    assert meta["shapefile"].endswith("North_Carolina_Simplified.shp")

    rows = _rows(path)
    assert len(rows) >= 2
    assert int(rows[-1]["iteration"]) == 3000              # the final row
    assert sum(int(r["iters_in_window"]) for r in rows) == 3000
    for row in rows:
        assert _bucket_sum(row) == pytest.approx(float(row["window_s"]),
                                                 abs=1e-4)
    for move in PF.MOVES:
        proposed = sum(int(r[f"{move}_proposed"]) for r in rows)
        valid = sum(int(r[f"{move}_valid"]) for r in rows)
        accepted = sum(int(r[f"{move}_accepted"]) for r in rows)
        if move == "repair":            # only with the county rule on
            assert proposed == 0
            continue
        assert proposed > 0, f"no {move} proposal was counted"
        assert accepted <= valid <= proposed
    assert sum(int(r[f"{m}_proposed"]) for m in PF.MOVES for r in rows) == 3000
    last = rows[-1]
    assert float(last["score"]) == pytest.approx(runner.state.current_score)
    assert float(last["best_score"]) == pytest.approx(runner.state.best_score)
    assert 0 < float(last["active_tolerance"]) <= 0.045
    assert int(last["history_capacity"]) >= int(last["history_n"]) > 0
    flips = [float(r["flip_attempts_mean"]) for r in rows
             if r["flip_attempts_mean"]]
    assert flips and all(1.0 <= v <= 100.0 for v in flips)


# ── The report ───────────────────────────────────────────────────────────────

def _synthetic_log(folder: Path, stamp="20260101_000000", windows=40) -> Path:
    """A run that goes wrong the way the Texas one does: flips get slow and
    stop finding valid moves, and memory climbs."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp}_perf.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PF.COLUMNS, restval="")
        writer.writeheader()
        iteration = 0
        for i in range(windows):
            late = i >= windows * 0.9
            flip_s = 4.0 if late else 0.004
            iters = 30 if late else 5000
            iteration += iters
            # Trees and scoring cost the same per call from start to finish;
            # only the flips change.
            recom2_s = (iters // 2) * 0.0002
            score_s = iters * 0.0001
            writer.writerow({
                "wall_time": "2026-01-01T00:00:00", "window_s": 5.0,
                "elapsed_s": 5.0 * (i + 1), "iteration": iteration,
                "iters_in_window": iters, "ips_window": iters / 5.0,
                "ips_overall": iteration / (5.0 * (i + 1)),
                "temperature": 100.0 / (i + 1), "active_tolerance": 0.045,
                "recom2_proposed": iters // 2, "recom2_valid": iters // 2,
                "recom2_s": recom2_s, "recom2_ms": 0.2,
                "recom3_proposed": 0, "recom3_valid": 0, "recom3_s": 0.0,
                "flip_proposed": 10, "flip_valid": 1 if late else 9,
                "flip_s": flip_s, "flip_ms": flip_s / 10 * 1000.0,
                "flip_attempts_mean": 95 if late else 3,
                "flip_attempts_max": 100 if late else 12,
                "score_calls": iters, "score_s": score_s, "score_ms": 0.1,
                "control_s": 5.0 - recom2_s - score_s - flip_s,
                "unaccounted_s": 0.0,
                "rss_bytes": (2900 if late else 400) * (1 << 20),
                "thread_cpu_s": 4.9, "cut_edges": 4000,
            })
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"shapefile": "/data/texas.shp", "precincts": 9712,
                   "counties": 254, "districts": 150, "pop_tolerance": 0.045,
                   "tolerance_ratchet_mode": "off", "county_bias": 15.0,
                   "flip_enabled": True, "n3_enabled": True,
                   "n3_probability": 0.25, "max_iterations": 1000000,
                   "annealing": {"enabled": True, "cooling_mode": "GUIDED"},
                   "scores": {"holistic_compactness": 50.0}, "cpu_count": 8,
                   "numba_num_threads": 8, "mosaic_version": "0.6.2",
                   "git_commit": "abc1234def"}, f)
    return path


def test_the_report_reads_a_log_and_ends_with_its_path(tmp_path, capsys):
    path = _synthetic_log(tmp_path)
    assert PR.main(["--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out.rstrip("\n").splitlines()
    assert out[-1] == f"PATH {path.resolve()}"
    text = "\n".join(out)
    # One line of settings from the sidecar.
    settings = [line for line in out if line.startswith("settings:")]
    assert len(settings) == 1
    for word in ("texas.shp", "9712 precincts", "254 counties",
                 "150 districts", "tol 4.5%", "county bias 15.0", "flips on",
                 "n=3 25%", "8 CPUs", "commit abc1234def"):
        assert word in settings[0], word
    # About a dozen windows, evenly spaced, the last one among them.
    start = out.index("ACROSS THE RUN") + 3
    table = out[start:out.index("", start) - 1]
    assert len(table) == PR.TABLE_ROWS
    assert table[-1].split()[0] == "0:03:20"               # 40 windows x 5 s
    # Where the time went, whole run and both tenths.
    assert "WHERE THE TIME WENT" in text
    assert "first 10%" in text and "last 10%" in text
    line = next(ln for ln in out if ln.startswith("flip proposals"))
    shares = [float(v.rstrip("%")) for v in line.split()[2:]]
    assert shares[1] < 1.0 and shares[2] == pytest.approx(80.0)


def test_the_report_flags_what_changed_by_more_than_five_times(tmp_path):
    report = PR.build_report(_synthetic_log(tmp_path))
    flagged = report.split("CHANGED MORE THAN 5x")[1]
    assert "flip proposals: 0.40 ms -> 400 ms" in flagged
    assert "valid flip proposals: 90% -> 10%" in flagged
    assert "RSS: 400 MB -> 2.8 GB" in flagged
    assert "iterations per second: 1,000.0 -> 6.0" in flagged
    assert "picks per flip proposal: 3.0 -> 95.0" in flagged
    # ... and not what held steady.
    lines = flagged.splitlines()
    assert not [ln for ln in lines if ln.startswith("score_plan:")]
    assert not [ln for ln in lines if ln.startswith("recom2 proposals:")]
    assert not [ln for ln in lines if ln.startswith("valid recom2")]


def test_the_report_picks_the_nth_most_recent_log(tmp_path, capsys):
    import os

    older = _synthetic_log(tmp_path, "20260101_000000")
    newer = _synthetic_log(tmp_path, "20260102_000000")
    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newer, (2_000_000, 2_000_000))
    assert PR.main(["--dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.rstrip().endswith(f"PATH {newer.resolve()}")
    assert PR.main(["--dir", str(tmp_path), "--nth", "2"]) == 0
    assert capsys.readouterr().out.rstrip().endswith(f"PATH {older.resolve()}")
    assert PR.main(["--dir", str(tmp_path), "--nth", "3"]) == 1
    assert "holds 2" in capsys.readouterr().err
    assert PR.main(["--dir", str(tmp_path / "nowhere")]) == 1


def test_the_report_reads_a_log_that_is_still_being_written(tmp_path):
    """A live run can be mid-row; the half-written line is left out."""
    path = _synthetic_log(tmp_path, windows=20)
    with open(path, "a", encoding="utf-8") as f:
        f.write("2026-01-01T00:01:45,105.0,5.0,99")           # no newline
    assert len(PR.read_rows(path)) == 20
    report = PR.build_report(path)
    assert report.splitlines()[-1] == f"PATH {path.resolve()}"
    # A log with only its header still reports, and still ends with the path.
    empty = tmp_path / "e" / "20260103_000000_perf.csv"
    empty.parent.mkdir()
    empty.write_text(",".join(PF.COLUMNS) + "\n")
    report = PR.build_report(empty)
    assert "no complete rows yet" in report
    assert report.splitlines()[-1] == f"PATH {empty.resolve()}"


def test_the_report_reads_a_real_runs_log(runner, tmp_path, monkeypatch,
                                          capsys):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MOSAIC_PERF", raising=False)
    monkeypatch.setattr(PF, "WINDOW_SECONDS", 0.2)
    _run(runner, iterations=2500)
    assert PR.main([]) == 0                    # finds output/run_logs itself
    out = capsys.readouterr().out.rstrip("\n").splitlines()
    (path,) = (tmp_path / "output" / "run_logs").glob("*_perf.csv")
    assert out[-1] == f"PATH {path.resolve()}"
    assert any("14 districts" in line for line in out)
    assert any(line.startswith("scoring (score_plan)") for line in out)


def test_the_report_needs_nothing_from_the_interface():
    """It has to run over SSH with no display, so it may not pull in the GUI
    -- or anything heavy -- on import."""
    import subprocess
    import sys

    code = ("import sys, mosaic.perf_report; "
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "('dearpygui', 'numpy', 'geopandas', 'numba') "
            "or m.startswith('mosaic.gui')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src")})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
