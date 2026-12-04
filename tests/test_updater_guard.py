"""Charts and panels are redrawn every frame from data the run thread is
still writing. Two things are pinned here: the history hands a reader one
snapshot at one length, and a chart that fails anyway is logged once and
skipped rather than taking the app -- and the run -- down with it."""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import numpy as np
import pytest

from mosaic.history import RunHistory

# ── One snapshot, one length ─────────────────────────────────────────────────


def _thinned_history(tail_iteration=None):
    """A history that has thinned itself (stride 4), so the newest iteration
    is usually not a recorded point and is appended as the tail."""
    h = RunHistory(8)
    h._config = object()
    for i in range(1, 30):
        if h.due(i):
            h.record(i, {"a": float(i), "b": float(-i)})
    assert h.stride > 1
    if tail_iteration is not None:
        h.tail = lambda: (tail_iteration, {"a": 1.5, "b": -1.5})
    return h


def test_asking_for_one_series_twice_keeps_it_aligned():
    """IndexError: index 153608 is out of bounds for axis 0 with size 153608.
    The Comet Plot with one measure on both axes asked for the same series
    twice; the tail was appended once per name, so that series came back one
    point longer than its iterations."""
    h = _thinned_history(tail_iteration=29)
    iters, cols = h.columns(("a", "a"), with_tail=True)
    assert len(cols["a"]) == len(iters)
    assert iters[-1] == 29 and cols["a"][-1] == 1.5
    once = h.columns(("a",), with_tail=True)
    assert np.array_equal(once[0], iters)
    assert np.array_equal(once[1]["a"], cols["a"])


@pytest.mark.parametrize("names", [("a", "b"), ("a", "a"), ("b", "a", "b"),
                                   ("a", "never_recorded")])
@pytest.mark.parametrize("tail", [None, 29])
def test_every_column_comes_back_at_the_iteration_axis_length(names, tail):
    h = _thinned_history(tail_iteration=tail)
    for with_tail in (False, True):
        iters, cols = h.columns(names, with_tail=with_tail)
        assert {len(col) for col in cols.values()} == {len(iters)}


def test_the_comet_plot_draws_with_one_measure_on_both_axes(app):
    saved = (app.state.history, app._phase_x_label, app._phase_y_label)
    h = RunHistory(8)
    h._config = object()
    for i in range(1, 30):
        if h.due(i):
            h.record(i, {"score_history": 100.0 - i})
    h.tail = lambda: (29, {"score_history": 71.0})
    try:
        app.state.history = h
        app._set_visual("comet", True)
        for _ in range(3):
            app.run_frame()
        app._set_phase_axis("x", "Score (total)")
        app._set_phase_axis("y", "Score (total)")
        app._phase_metric_sig = tuple(app._phase_available_labels())
        assert app._panel_live("panel_phase")
        app._update_phase_plot()            # raised IndexError before
        xs, ys = dpg.get_value("phase_head")[:2]
        assert list(xs) == list(ys) == [71.0]
    finally:
        app.state.history = saved[0]
        app._set_phase_axis("x", saved[1])
        app._set_phase_axis("y", saved[2])
        app._set_visual("comet", False)
        app.run_frame()


# ── A chart that fails is skipped, not fatal ─────────────────────────────────

def test_a_failing_updater_is_logged_once_and_skipped(app, tmp_path,
                                                      monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(app, "_updater_strict", False)
    monkeypatch.setattr(app, "_updater_errors", {})
    calls = {"comet": 0, "district": 0}

    def broken():
        calls["comet"] += 1
        raise IndexError("index 153608 is out of bounds for axis 0 with "
                         "size 153608")

    real_district = app._update_district_info_table

    def district():
        calls["district"] += 1
        real_district()

    monkeypatch.setattr(app, "_update_phase_plot", broken)
    monkeypatch.setattr(app, "_update_district_info_table", district)
    for _ in range(5):
        app.run_frame()                     # does not raise

    # The broken chart was tried every frame and skipped every frame; the
    # updaters either side of it still ran.
    assert calls["comet"] == 5 and calls["district"] == 5
    assert app._updater_errors == {"comet_plot": 5}
    # One crash log, with the traceback and which updater it was.
    logs = list((tmp_path / "crashes").glob("*.log"))
    assert len(logs) == 1
    text = logs[0].read_text(encoding="utf-8")
    assert "IndexError: index 153608" in text
    assert "comet_plot" in text and "interface updater" in text
    assert "Traceback" in text


def test_each_updater_is_reported_separately(app, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(app, "_updater_strict", False)
    monkeypatch.setattr(app, "_updater_errors", {})

    def boom(*_args, **_kwargs):
        raise ValueError("no")

    monkeypatch.setattr(app, "_update_collinearity", boom)
    monkeypatch.setattr(app, "_update_county_rule", boom)
    monkeypatch.setattr(app, "_refresh_ens_hist", boom)
    for _ in range(3):
        app.run_frame()
    assert app._updater_errors == {"collinearity": 3, "county_rule": 3,
                                   "batch_histogram": 3}
    assert len(list((tmp_path / "crashes").glob("*.log"))) == 3


def test_the_guard_is_on_the_interface_thread_only():
    """The search must end on an error, with its own crash log; skipping a
    step there would leave a plan and a score that disagree."""
    import inspect

    from mosaic.gui import runner
    assert "_guard(" not in inspect.getsource(runner)


def test_tests_see_updater_errors(app):
    """The shared app raises instead of skipping, so a chart broken by a
    change fails the suite rather than being logged and forgotten."""
    assert app._updater_strict is True
    with pytest.raises(ZeroDivisionError):
        with app._guard("anything"):
            1 / 0
