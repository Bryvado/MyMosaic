"""Texas House county rule through the interface: the Annealing Settings
block, presets and the configuration snapshot, the status line and the County
Rule view. Drives the real window (the shared `app` fixture)."""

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


def test_off_by_default_and_the_controls_fold_away(app):
    assert dpg.get_value(app._rule_enabled) is False
    assert not dpg.is_item_shown("county_rule_controls")
    assert dpg.get_value(app._rule_ramp) == 30
    assert dpg.get_value(app._rule_lock) == 70
    assert dpg.get_value(app._rule_weight_start) == 0.0
    assert dpg.get_value(app._rule_weight_end) == 50.0
    assert default_preset()["county_rule"]["enabled"] is False
    # Run-level settings: locked while a run is in flight.
    for attr in ("_rule_enabled", "_rule_ramp", "_rule_lock",
                 "_rule_weight_start", "_rule_weight_end"):
        assert attr in app._RUN_LOCKED_WIDGETS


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
                             "end_weight": 80.0}
    try:
        app._apply_preset(preset)
        assert dpg.get_value(app._rule_enabled) is True
        assert dpg.is_item_shown("county_rule_controls")
        assert app._preset_from_widgets()["county_rule"] == preset["county_rule"]
        assert (app._snapshot_config()["preset"]["county_rule"]
                == preset["county_rule"])
        assert app._capture_run_settings()
        assert app.state.county_rule == CR.CountyRuleConfig(
            enabled=True, ramp_start=0.2, lock=0.6, weight_start=1.5,
            weight_end=80.0)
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
        assert not dpg.is_item_shown("county_rule_controls")
        assert app._capture_run_settings()
        assert app.state.county_rule == CR.CountyRuleConfig()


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
        table = [row for row in CR.county_table(
            plan, r.county_array, r.populations, k, ideal)
            if row["violations"]]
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
        assert shown[0][:7] == [
            r.county_names[worst["county"]], f"{worst['population']:,.0f}",
            str(worst["allowed"]), str(worst["touching"]),
            str(worst["inside"]), str(worst["crossing"]),
            str(worst["violations"])]
        assert shown[0][7] and all(p.startswith("district ") for p in shown[0][7])
        total = sum(row["violations"] for row in table)
        assert f"Total violations {total} " in dpg.get_value(app._rule_view_summary)
        assert total == CR.brute_force_violations(
            plan, r.county_array, r.populations, ideal)
    finally:
        dpg.set_value(app._panel_rule_item, False)
        app._on_panel_rule_toggle()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])
