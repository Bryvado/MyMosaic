"""Total Perimeter and the Wasserman rules score in the real window: the
switches reach the run, the charts draw, District Info shows perimeters, and
both settings survive a preset written to TOML and read back."""

from __future__ import annotations

import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest

from mosaic.gui.state import AlgorithmStatus
from mosaic.presets import read_preset, to_score_config, write_preset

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


@pytest.fixture
def switched_on(loaded):
    app = loaded
    saved = {a: dpg.get_value(getattr(app, a)) for a in (
        "_tp_enabled", "_cs_enabled", "_wass_enabled", "_hc_enabled")}
    dpg.set_value(app._hc_enabled, False)
    dpg.set_value(app._tp_enabled, True)
    dpg.set_value(app._cs_enabled, False)
    dpg.set_value(app._wass_enabled, True)
    app._score_changed()
    yield app
    for attr, value in saved.items():
        dpg.set_value(getattr(app, attr), value)
    app._score_changed()


def test_geographic_map_shows_the_crs_warning(loaded):
    app = loaded
    assert dpg.is_item_shown(app._crs_warning_lbl)
    assert "projected CRS" in dpg.get_value(app._crs_warning_lbl)


def test_switches_reach_the_score_config(switched_on):
    cfg = switched_on._build_score_config()
    assert cfg.weight_total_perimeter == 1
    # Wasserman rules is its own score; Classic Splitting is off.
    assert cfg.weight_wasserman_splits > 0 and cfg.weight_wasserman_shortfall > 0
    assert cfg.weight_county_excess == 0 and cfg.weight_county_unified == 0


def test_a_run_charts_both(switched_on):
    app = switched_on
    dpg.set_value(app._num_districts, 6)
    dpg.set_value(app._iterations, 150)
    dpg.set_value(app._seed, 3)
    for panel, item in (("panel_tp", app._panel_tp_item),
                        ("panel_wass", app._panel_wass_item),
                        ("panel_district_info", None)):
        dpg.configure_item(panel, show=True)
        if item is not None:
            dpg.set_value(item, True)
    try:
        app._on_run()
        assert _pump(app, lambda: app.state.status in (
            AlgorithmStatus.COMPLETED, AlgorithmStatus.ERROR), 240.0)
        assert app.state.status is AlgorithmStatus.COMPLETED, app.state.error_message
        for _ in range(5):
            app.run_frame()

        # Penalty anchored on the starting plan, the measurement in natural units.
        hist = app.state.history
        _, tp = hist.series("total_perimeter_history")
        assert len(tp) > 0 and float(tp.min()) > 0
        assert len(dpg.get_value("tp_series")[0]) > 0
        assert not dpg.is_item_shown("wass_inactive_lbl")
        _, cap = hist.series("county_split_cap_history")
        assert set(cap.tolist()) == {5.0}
        assert len(dpg.get_value("cs_wass_total_series")[0]) > 0
        dpg.configure_item("panel_district_info", show=True)
        for _ in range(4):                   # a window is live a frame late
            app._dist_info_last_iter = -1
            app.run_frame()
        # Geographic map: per-district perimeter shown in degrees.
        assert dpg.get_value("di_r0_perim").endswith("°")
    finally:
        for panel, item in (("panel_tp", app._panel_tp_item),
                            ("panel_wass", app._panel_wass_item),
                            ("panel_district_info", None)):
            dpg.configure_item(panel, show=False)
            if item is not None:
                dpg.set_value(item, False)


def test_preset_round_trip(switched_on, tmp_path):
    app = switched_on
    dpg.set_value(app._w_total_perimeter, 7)
    preset = app._preset_from_widgets()
    assert preset["total_perimeter"] == {"enabled": True, "weight": 7}
    assert preset["wasserman_rules"]["enabled"] is True

    path = tmp_path / "p.toml"
    write_preset(path, preset)
    text = path.read_text(encoding="utf-8")
    assert "[total_perimeter]" in text and "[wasserman_rules]" in text
    back, notes = read_preset(path)
    assert not notes
    cfg = to_score_config(back)
    assert cfg.weight_total_perimeter == 7.0 and cfg.weight_wasserman_splits > 0

    dpg.set_value(app._tp_enabled, False)
    dpg.set_value(app._wass_enabled, False)
    dpg.set_value(app._w_total_perimeter, 1)
    app._apply_preset(back)
    assert dpg.get_value(app._tp_enabled) is True
    assert dpg.get_value(app._wass_enabled) is True
    assert dpg.get_value(app._w_total_perimeter) == 7
