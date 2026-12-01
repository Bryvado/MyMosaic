"""A run that dies says so, and stops looking alive.

When the search thread raised -- the complex-total TypeError was the case that
found this -- the runner marked the run ERROR but never recorded when it
stopped. The interface then went on dividing the iteration count by a clock
that kept running, and showed an iteration rate falling steadily toward zero,
which read as a live run slowing down rather than a dead one.

These check both halves: the runner records the failure and the time, even if
its crash log cannot be written, and the interface shows no rate for a failed
run and the error in the status line.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from mosaic.gui.state import AlgorithmStatus
from mosaic.recom.annealing import AnnealingConfig
from mosaic.scoring.score import ScoreConfig

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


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


def _arm(runner):
    state = runner.state
    state.reset_run()
    state.update(
        num_districts=8, pop_tolerance=0.05, max_iterations=2000, seed=1,
        score_config=ScoreConfig(weight_holistic_compactness=50.0),
        # Annealing on: the comparison that crashed only runs under it.
        annealing_config=AnnealingConfig(enabled=True),
        tolerance_ratchet_mode="off", tree_mode="compiled",
        county_bias_enabled=False, county_bias=5.0,
        n3_probability=0.0, n3_max_attempts_per_stage=20,
        flip_enabled=False, flip_midpoint=0.835,
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    return state


def _complex_after(monkeypatch, calls: int):
    """Make score_plan return a complex total from its `calls`-th call on,
    which is exactly what the unclamped shortfall did, so the run fails at
    the same line, `proposed_ps.total > current_ps.total`."""
    from mosaic.gui import runner as R

    real = R.score_plan
    seen = {"n": 0}

    def scored(*args, **kwargs):
        ps = real(*args, **kwargs)
        seen["n"] += 1
        if seen["n"] >= calls:
            ps = replace(ps, total=complex(ps.total, -3.3e-22))
        return ps

    monkeypatch.setattr(R, "score_plan", scored)


def test_a_run_that_dies_is_marked_error_with_its_stop_time(
        runner, monkeypatch, tmp_path):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    _complex_after(monkeypatch, calls=200)
    state = _arm(runner)
    before = time.time()
    runner.run_algorithm()                 # returns: the thread would end here

    assert state.status is AlgorithmStatus.ERROR
    assert "TypeError" in state.error_message
    assert "not supported between instances of 'complex'" in state.error_message
    assert "(log: " in state.error_message          # the crash log was written
    # When it stopped, so the interface can stop the clock.
    assert before <= state.end_time <= time.time()
    assert state.end_time > state.start_time > 0
    assert state.current_iteration > 0


def test_a_crash_log_that_cannot_be_written_still_leaves_the_run_marked(
        runner, monkeypatch, tmp_path):
    """The status used to be set after the crash log. A crash log that itself
    raised aborted the handler, and the run stayed RUNNING forever."""
    import mosaic.crash

    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    _complex_after(monkeypatch, calls=200)

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(mosaic.crash, "write_crash_log", broken)
    state = _arm(runner)
    runner.run_algorithm()

    assert state.status is AlgorithmStatus.ERROR
    assert "TypeError" in state.error_message
    assert "(log: " not in state.error_message
    assert state.end_time > state.start_time > 0


# ── The interface ────────────────────────────────────────────────────────────

def _failed(app, *, end_time: float | None, message="TypeError: boom"):
    """Put the shared state where a run that died leaves it."""
    import mosaic.gui.app.runner_mixin  # noqa: F401  (the app is built)

    now = time.time()
    app.state.update(
        status=AlgorithmStatus.ERROR, error_message=message,
        status_message="Running ReCom...",
        start_time=now - 120.0, end_time=now - 60.0 if end_time is None
        else end_time, pause_time=0.0,
        current_iteration=50_000, max_iterations=1_000_000,
    )


def test_a_failed_run_shows_no_rate_and_the_error(app):
    import dearpygui.dearpygui as dpg

    _failed(app, end_time=None, message="TypeError: '>' not supported between "
                                        "instances of 'complex' and 'float'")
    try:
        app.run_frame()
        status = dpg.get_value(app._status_txt)
        assert status.startswith("ERROR — TypeError")
        assert "complex" in status
        assert dpg.get_value(app._ips_txt) == "--"
        assert dpg.get_value(app._eta_txt) == "--"
        # The clock stopped when the run did, a minute after it started.
        assert dpg.get_value(app._time_txt) == app_fmt(60.0)
        shown = dpg.get_value(app._time_txt)
        time.sleep(1.1)
        app.run_frame()
        assert dpg.get_value(app._time_txt) == shown     # not counting on
        assert dpg.get_value(app._ips_txt) == "--"
    finally:
        app._on_reset()
        app.run_frame()


def test_a_failed_run_with_no_stop_time_still_shows_no_rate(app):
    """The display does not depend on the runner having recorded the time:
    with no end time it shows no rate and leaves the clock alone, rather than
    measuring the run against a clock that is still going."""
    import dearpygui.dearpygui as dpg

    _failed(app, end_time=0.0)
    try:
        dpg.set_value(app._time_txt, "frozen")
        app.run_frame()
        assert dpg.get_value(app._ips_txt) == "--"
        assert dpg.get_value(app._eta_txt) == "--"
        assert dpg.get_value(app._time_txt) == "frozen"
        assert dpg.get_value(app._status_txt).startswith("ERROR")
    finally:
        app._on_reset()
        app.run_frame()


def test_a_live_run_still_shows_its_rate(app):
    """The other side: nothing about a running run's tiles changed."""
    import dearpygui.dearpygui as dpg

    now = time.time()
    app.state.update(status=AlgorithmStatus.RUNNING, status_message="",
                     error_message="", start_time=now - 10.0, end_time=0.0,
                     pause_time=0.0, current_iteration=5_000,
                     max_iterations=10_000)
    try:
        app.run_frame()
        rate = dpg.get_value(app._ips_txt)
        assert rate != "--"
        assert 400 <= float(rate.replace(",", "")) <= 600
        assert dpg.get_value(app._eta_txt).endswith("left")
    finally:
        app.state.update(status=AlgorithmStatus.IDLE)
        app._on_reset()
        app.run_frame()


def app_fmt(seconds: float) -> str:
    """The interface's own duration format, for comparing tiles."""
    from mosaic.gui.app.updates_mixin import _fmt_dur

    return _fmt_dur(seconds)
