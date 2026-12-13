"""Texas House county rule through the interface: its controls in the Rules
menu's dialog, presets and the configuration snapshot, the status line and
the County Rule view. Drives the real window (the shared `app` fixture)."""

from __future__ import annotations

import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np
import pytest

from mosaic import county_rule as CR
from mosaic.gui.state import AlgorithmStatus
from mosaic.presets import default_preset

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


def _pump(app, until, timeout: float = 180.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.run_frame()
        if until():
            return True
    return False


@pytest.fixture(scope="module")
def loaded(app):
    if app.runner is None or app.runner.graph is None:
        app._on_shapefile_selected(None, {"file_path_name": str(SHAPEFILE)})
        assert _pump(app, lambda: dpg.is_item_shown("shp_dialog")
                     or app.state.get("status")[0] == AlgorithmStatus.ERROR)
        app._shp_dialog._on_confirm_click()
    assert _pump(app, lambda: (app.runner.graph is not None
                               and app.map_view is not None
                               and app.map_view._loaded)
                 or app.state.get("status")[0] == AlgorithmStatus.ERROR), (
        app.state.error_message or "the map never loaded")
    return app


def _inside(item, root) -> bool:
    while item:
        if item == dpg.get_alias_id(root) or item == root:
            return True
        item = dpg.get_item_parent(item)
    return False


def test_off_by_default_and_the_controls_live_in_the_rules_dialog(app):
    assert dpg.get_value(app._rule_enabled) is False
    assert app._rules_active == "none"
    # Moved from Annealing Settings to Rules > Texas House county rule, where
    # Apply and Clear rule set drive the switch: its checkbox is out of sight.
    controls = dpg.get_alias_id("county_rule_controls")
    assert _inside(controls, "popup_rules_house")
    assert not _inside(controls, "popup_opt")
    assert dpg.is_item_shown("county_rule_controls")
    assert not dpg.is_item_shown(app._rule_enabled)
    assert dpg.get_value(app._rule_ramp) == 30
    assert dpg.get_value(app._rule_lock) == 70
    assert dpg.get_value(app._rule_weight_start) == 0.0
    assert dpg.get_value(app._rule_weight_end) == 50.0
    assert dpg.get_value(app._rule_legal) == pytest.approx(5.0)
    assert default_preset()["county_rule"]["enabled"] is False
    assert default_preset()["county_rule"]["legal_variation_pct"] == 5.0
    # Run-level settings: locked while a run is in flight.
    for attr in ("_rule_enabled", "_rule_ramp", "_rule_lock",
                 "_rule_weight_start", "_rule_weight_end", "_rule_legal",
                 "_rule_repair_rate"):
        assert attr in app._RUN_LOCKED_WIDGETS
    assert dpg.get_value(app._rule_repair_rate) == pytest.approx(0.25)


def test_the_sliders_keep_lock_after_ramp_start(app):
    try:
        dpg.set_value(app._rule_ramp, 85)
        app._on_county_rule_ramp()
        assert dpg.get_value(app._rule_lock) == 85
        dpg.set_value(app._rule_lock, 40)
        app._on_county_rule_lock()
        assert dpg.get_value(app._rule_ramp) == 40
    finally:
        app._apply_preset(default_preset())


def test_the_option_reaches_the_run_presets_and_snapshots(loaded):
    app = loaded
    preset = default_preset()
    preset["county_rule"] = {"enabled": True, "ramp_start_pct": 20,
                             "lock_pct": 60, "start_weight": 1.5,
                             "end_weight": 80.0, "legal_variation_pct": 7.5,
                             "repair_rate": 0.4}
    try:
        app._apply_preset(preset)
        assert dpg.get_value(app._rule_enabled) is True
        # A preset with the rule on makes its rule set the active one.
        assert app._rules_active == "house"
        assert app._preset_from_widgets()["rule_set"]["active"] == "house"
        assert app._preset_from_widgets()["county_rule"] == preset["county_rule"]
        assert (app._snapshot_config()["preset"]["county_rule"]
                == preset["county_rule"])
        assert app._capture_run_settings()
        assert app.state.county_rule == CR.CountyRuleConfig(
            enabled=True, ramp_start=0.2, lock=0.6, weight_start=1.5,
            weight_end=80.0, legal_variation=0.075, repair_rate=0.4)
        # Without a County column the option cannot be on.
        county = app.runner.county_array
        app.runner.county_array = None
        try:
            assert app._county_rule_config().enabled is False
            app._sync_county_rule_available(False)
            assert dpg.get_value(app._rule_enabled) is False
            assert not dpg.get_item_configuration(app._rule_enabled)["enabled"]
        finally:
            app.runner.county_array = county
            app._sync_county_rule_available(True)
        assert dpg.get_item_configuration(app._rule_enabled)["enabled"]
    finally:
        app._apply_preset(default_preset())
        assert app._rules_active == "none"
        assert app._capture_run_settings()
        assert app.state.county_rule == CR.CountyRuleConfig()
        assert app.state.rule_set is None


def test_the_status_line_shows_phase_v_and_cap(app):
    try:
        app.state.update(rule_phase=CR.RAMP, rule_V=42, rule_cap=40,
                         rule_rejects=1234)
        app._update_county_rule()
        assert dpg.is_item_shown(app._rule_txt)
        line = dpg.get_value(app._rule_txt)
        assert "Ramp" in line and "V 42" in line and "cap 40" in line
        assert "1,234" in line
        app.state.update(rule_phase=CR.FREE, rule_V=50, rule_cap=None)
        app._update_county_rule()
        assert "Free" in dpg.get_value(app._rule_txt)
        assert "no cap" in dpg.get_value(app._rule_txt)
    finally:
        app.state.update(rule_phase="", rule_V=0, rule_cap=None,
                         rule_rejects=0)
        app._update_county_rule()
    assert not dpg.is_item_shown(app._rule_txt)


def test_the_view_lists_each_county_with_violations(loaded):
    from mosaic.recom import create_initial_partition
    app = loaded
    r = app.runner
    k = 14
    plan = create_initial_partition(r.graph, r.populations, k, 0.045,
                                    seed=3).astype(np.int32)
    saved = app.state.get("current_assignment", "num_districts")
    try:
        app.state.update(current_assignment=plan, num_districts=k)
        dpg.set_value(app._panel_rule_item, True)
        app._on_panel_rule_toggle()
        for _ in range(3):
            app.run_frame()
        app._rule_view_sig = None
        app._update_county_rule_view()
        ideal = r.populations.sum() / k
        tol = app._rule_legal_variation()
        table = CR.county_table(plan, r.county_array, r.populations, k, ideal,
                                tol)
        assert table                                    # a raw plan has some
        rows = dpg.get_item_children("county_rule_table", 1)
        assert len(rows) == len(table)
        def text(cell):
            # The county is a selectable (click to zoom), the pieces a group.
            kind = dpg.get_item_type(cell)
            if kind.endswith("mvSelectable"):
                return dpg.get_item_label(cell)
            if kind.endswith("mvGroup"):
                return [dpg.get_item_label(p) for p in dpg.get_item_children(cell, 1)]
            return dpg.get_value(cell)

        shown = [[text(cell) for cell in dpg.get_item_children(row, 1)]
                 for row in rows]
        # Most violations first, then most people.
        worst = max(table, key=lambda row: (row["violations"], row["population"]))
        assert shown[0][:9] == [
            r.county_names[worst["county"]], f"{worst['population']:,.0f}",
            f"{worst['ratio']:.2f}", worst["class"],
            "-" if worst["kind"] == CR.SMALL else str(worst["need"]),
            str(worst["inside"]), str(worst["touching"]),
            str(worst["crossing"]), str(worst["violations"])]
        assert shown[0][9] and all(p.startswith("district ") for p in shown[0][9])
        total = sum(row["violations"] for row in table)
        assert f"Total violations {total} " in dpg.get_value(app._rule_view_summary)
        assert total == CR.brute_force_violations(
            plan, r.county_array, r.populations, ideal, tol)
    finally:
        dpg.set_value(app._panel_rule_item, False)
        app._on_panel_rule_toggle()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])


# ── County Rule Status ───────────────────────────────────────────────────────

def _plan(app, k=14):
    from mosaic.recom import create_initial_partition
    r = app.runner
    return create_initial_partition(r.graph, r.populations, k, 0.045,
                                    seed=3).astype(np.int32)


def _option(app, on: bool) -> None:
    dpg.set_value(app._rule_enabled, on)
    app._on_county_rule_toggle()


def test_the_status_window_comes_and_goes_with_the_option(loaded):
    app = loaded
    assert not dpg.is_item_shown("panel_rule_status")
    assert not dpg.get_item_configuration(
        app._panel_rule_status_item)["enabled"]
    try:
        _option(app, True)
        assert dpg.is_item_shown("panel_rule_status")
        # It can be closed and opened again from the Views menu.
        dpg.set_value(app._panel_rule_status_item, False)
        app._on_panel_rule_status_toggle()
        assert not dpg.is_item_shown("panel_rule_status")
        dpg.set_value(app._panel_rule_status_item, True)
        app._on_panel_rule_status_toggle()
        assert dpg.is_item_shown("panel_rule_status")
    finally:
        _option(app, False)
    assert not dpg.is_item_shown("panel_rule_status")


def test_the_status_window_headline_histogram_and_bars(loaded):
    app = loaded
    r = app.runner
    k = 14
    plan = _plan(app, k)
    saved = app.state.get("current_assignment", "num_districts")
    try:
        app.state.update(current_assignment=plan, num_districts=k)
        _option(app, True)
        for _ in range(3):
            app.run_frame()
        app._rule_status_sig = None
        app._update_county_rule_status()
        tol = app._rule_legal_variation()
        tally = CR.RuleTally(r.county_array, r.populations, k,
                             r.populations.sum() / k, tol, plan)
        assert tally.V > 0
        assert dpg.get_value(app._rule_status_v) == f"V {tally.V:,}"
        assert dpg.is_item_shown(app._rule_status_ideal)
        assert app.rule_headline(0) == "meets rule"
        want = CR.violation_histogram(tally.viol, tally.contested())
        assert [len(b) for b in app._rule_bins] == want
        n = int(tally.contested().sum())
        assert dpg.get_value(app._rule_hist_caption) == (
            f"{n} contested counties")
        total, over, under = app.total_deviation(plan, r.populations, k)
        assert total == pytest.approx(over + under)
        assert f"{total:.2f}%" in dpg.get_value(app._rule_status_dev)
        # Bars: counts above them, the ideal bar neutral, the rest the red
        # ramp.
        from mosaic.excess_splits import EXCESS_BINS
        assert app._bar_color(2) == EXCESS_BINS[1][2]
        assert app._bar_color(0) not in [rgb for *_x, rgb in EXCESS_BINS]
        # Hovering a bar lists its counties.
        bar = next(i for i in (1, 2, 3) if want[i])
        app._rule_bar_hover = None
        app.rule_bar_hover(bar)
        tip = dpg.get_value(app._rule_hist_tip)
        assert all(r.county_names[c] in tip for c in app._rule_bins[bar][:5])
        # Clicking it turns the layer on, narrowed to those counties.
        app.rule_bar_click(bar)
        assert dpg.get_value(app._rule_overlay) is True
        assert app.map_view.rule_filter == set(app._rule_bins[bar])
        frame = app.map_view.compose_rgba(plan, k)
        assert frame is not None
        dpg.set_value(app._rule_overlay, False)
        app._on_rule_overlay_toggle()
        assert app.map_view.rule_filter is None
    finally:
        _option(app, False)
        dpg.set_value(app._rule_overlay, False)
        app._on_rule_overlay_toggle()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])


def test_the_assignments_export_carries_the_county_table(loaded, tmp_path):
    app = loaded
    plan = _plan(app)
    saved = app.state.get("current_assignment", "num_districts")
    try:
        app.state.update(current_assignment=plan, num_districts=14)
        out = tmp_path / "plan.csv"
        assert app._write_county_rule_sidecar(plan, out) is None   # off
        _option(app, True)
        side = app._write_county_rule_sidecar(plan, out)
        assert side == tmp_path / "plan.county_rule.csv"
        import csv
        rows = list(csv.DictReader(open(side, encoding="utf-8")))
        want = app.rule_table_rows(plan)
        assert len(rows) == len(want) > 0
        assert rows[0]["county"] == want[0]["county"]
        assert int(rows[0]["violations"]) == want[0]["violations"]
        assert sum(int(x["violations"]) for x in rows) == sum(
            w["violations"] for w in want)
    finally:
        _option(app, False)
        app.state.update(current_assignment=saved[0], num_districts=saved[1])


def _rule_run(app, iterations=500):
    import threading

    from mosaic.scoring import ScoreConfig
    state = app.state
    state.reset_run()
    state.update(
        num_districts=14, pop_tolerance=0.045, max_iterations=iterations,
        seed=5, shapefile_path=str(SHAPEFILE),
        score_config=ScoreConfig(weight_cut_edges=1.0),
        county_rule=CR.CountyRuleConfig(enabled=True, ramp_start=0.2,
                                        lock=0.6),
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    thread = threading.Thread(target=app.runner.run_algorithm, daemon=True)
    thread.start()
    while thread.is_alive():
        app.run_frame()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    return (state.current_assignment.copy(), state.best_assignment.copy(),
            state.successful_steps, state.rule_V, state.rule_rejects)


@pytest.mark.parametrize("light", [False, True])
def test_the_window_layer_and_view_do_not_change_a_rule_run(loaded, light):
    from mosaic.history import RULE_V
    app = loaded
    was_light = app._light_rendering
    saved = app.state.get("current_assignment", "num_districts")
    app._set_light_rendering(light)
    try:
        closed = _rule_run(app)
        _option(app, True)
        dpg.set_value(app._rule_overlay, True)
        app._on_rule_overlay_toggle()
        dpg.set_value(app._panel_rule_item, True)
        app._on_panel_rule_toggle()
        shown = _rule_run(app)
        for _ in range(3):              # the frames after the run's last step
            app.run_frame()
        # The sparkline drew V over the run, and the window kept up.
        _iters, v = app.state.history.series(RULE_V)
        assert np.isfinite(v).sum() > 10
        assert dpg.get_item_children(app._rule_spark, 2)
        assert dpg.get_value(app._rule_status_v) in (
            "meets rule", f"V {app.state.rule_V:,}")
    finally:
        _option(app, False)
        dpg.set_value(app._rule_overlay, False)
        app._on_rule_overlay_toggle()
        dpg.set_value(app._panel_rule_item, False)
        app._on_panel_rule_toggle()
        app._set_light_rendering(was_light)
        app.state.update(county_rule=CR.CountyRuleConfig())
        app.state.reset_run()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])
    assert np.array_equal(closed[0], shown[0]), "the final plan changed"
    assert np.array_equal(closed[1], shown[1]), "the best plan changed"
    assert closed[2:] == shown[2:], "the accepted moves changed"


def test_a_run_tolerance_too_tight_for_an_exact_fit_is_warned(loaded):
    """Nine districts: Mecklenburg and Wake are exact fits of one district
    at the 5% legal variation, but neither is within 1% of ideal. The
    warning under Legal variation, and the County Rule view's header, say
    the rule cannot reach zero; a looser run tolerance clears it, and the
    classes do not move with the run tolerance."""
    from mosaic.recom import create_initial_partition
    app = loaded
    r = app.runner
    k = 9
    names = r.county_names
    saved = (dpg.get_value(app._num_districts), dpg.get_value(app._tolerance),
             app.state.get("current_assignment", "num_districts"))
    try:
        dpg.set_value(app._rule_enabled, True)
        app._on_county_rule_toggle()
        dpg.set_value(app._num_districts, k)
        dpg.set_value(app._tolerance, 1.0)
        app._update_county_rule()
        assert dpg.is_item_shown(app._rule_reach_warning)
        warning = dpg.get_value(app._rule_reach_warning)
        listed = app.rule_unreachable()
        assert len(listed) == 2
        for c, _r, f in listed:
            assert names[c] in warning and f == [1]
        assert "cannot reach zero" in warning
        assert "legal variation 5.00%" in warning

        # The view's header: the legal variation, the run tolerance, and
        # the same warning.
        plan = create_initial_partition(r.graph, r.populations, k, 0.05,
                                        seed=3).astype(np.int32)
        app.state.update(current_assignment=plan, num_districts=k)
        dpg.set_value(app._panel_rule_item, True)
        app._on_panel_rule_toggle()
        app._rule_view_sig = None
        app._update_county_rule_view()
        header = dpg.get_value(app._rule_view_summary)
        assert "legal variation +/-5.00%" in header
        assert "run tolerance 1.00%" in header
        assert "cannot reach zero" in header
        # Classes from the legal variation: the view's V is the one counted
        # at 5% whatever the run tolerance.
        ideal = r.populations.sum() / k
        tally = app._county_tally_for(plan, k)
        assert tally.V == CR.count_violations(
            plan, r.county_array, r.populations, k, ideal, 0.05)

        # At a 5% run tolerance every exact fit can be divided: no warning.
        dpg.set_value(app._tolerance, 5.0)
        app._update_county_rule()
        assert not dpg.is_item_shown(app._rule_reach_warning)
        assert app._county_tally_for(plan, k).V == tally.V
        app._rule_view_sig = None
        app._update_county_rule_view()
        assert "cannot reach zero" not in dpg.get_value(app._rule_view_summary)
    finally:
        dpg.set_value(app._panel_rule_item, False)
        app._on_panel_rule_toggle()
        dpg.set_value(app._num_districts, saved[0])
        dpg.set_value(app._tolerance, saved[1])
        app.state.update(current_assignment=saved[2][0],
                         num_districts=saved[2][1])
        app._apply_preset(default_preset())
        app._update_county_rule()
    assert not dpg.is_item_shown(app._rule_reach_warning)
