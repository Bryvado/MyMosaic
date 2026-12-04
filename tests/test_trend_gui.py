"""Two-election trend through the interface: the second election row, the
Trend settings group, the Older / Newer / Projected selectors, presets and the
configuration snapshot. Drives the real window (the shared `app` fixture)."""

from __future__ import annotations

import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np
import pytest

from mosaic.gui.state import AlgorithmStatus
from mosaic.scoring import trend as TR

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
    """The sample map (one election), loaded once for this module."""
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
    assert app.state.get("status")[0] != AlgorithmStatus.ERROR
    return app


@pytest.fixture
def second_election(loaded):
    """Give the loaded map an older election for one test, then take it away.

    Done on the runner rather than by reloading a file: the sample shapefile
    has one election, and the interface reads the runner either way."""
    app = loaded
    runner = app.runner
    saved = (list(runner.election_arrays), list(runner.election_years),
             app._loaded_config)
    dem, gop = runner.election_arrays[0]
    rng = np.random.default_rng(7)
    total = dem + gop
    share = np.clip(dem / np.maximum(total, 1)
                    + rng.normal(0.02, 0.03, len(dem)), 0.01, 0.99)
    old_dem = np.round(total * 0.8 * share).astype(np.int64)
    old_gop = np.round(total * 0.8).astype(np.int64) - old_dem
    runner.election_arrays = [(old_dem, old_gop), (dem, gop)]
    runner.election_years = [2020, 2024]
    app._sync_trend_widgets()
    app._apply_trend_view()
    yield app
    runner.election_arrays, runner.election_years, app._loaded_config = saved
    app._sync_trend_widgets()
    mv = app.map_view
    mv._dem_votes, mv._gop_votes, mv.partisan_trend = (
        *runner.primary_election(), None)
    app.run_frame()


def _plan(app, k=14):
    from mosaic.recom import create_initial_partition
    plan = create_initial_partition(app.runner.graph, app.runner.populations,
                                    k, 0.045, seed=3).astype(np.int32)
    app.state.update(current_assignment=plan, num_districts=k)
    return plan


# ── One election: nothing shows ──────────────────────────────────────────────

def test_one_election_hides_every_trend_control(loaded):
    app = loaded
    assert app.runner.election_roles() is None
    assert not dpg.get_item_configuration("trend_group")["show"]
    assert not dpg.get_item_configuration(app._trend_map_combo)["show"]
    assert not dpg.get_item_configuration(app._trend_win_combo)["show"]
    assert app._trend_now() is None
    cfg = app._build_score_config()
    assert cfg.trend_target_year is None and cfg.trend_statewide_share is None
    assert app.runner.score_kwargs(14, 0.045, cfg)["trend"] is None
    assert app.map_view.partisan_trend is None
    # Any view reads the one election there is.
    plan = _plan(app)
    newer = app._view_shares("newer", plan, 14)
    for view in TR.VIEWS:
        assert np.array_equal(app._view_shares(view, plan, 14), newer)


# ── Shapefile Setup ──────────────────────────────────────────────────────────

def test_the_dialog_takes_a_second_election_and_wants_years(loaded):
    from mosaic.io.inspect import inspect_shapefile

    app = loaded
    dialog = app._shp_dialog
    confirmed = []
    original = dialog._confirm_cb
    dialog._confirm_cb = lambda insp, config: confirmed.append(config)
    try:
        dialog.populate(inspect_shapefile(str(SHAPEFILE)))
        assert len(dialog._election_active) == 1          # the detected pair
        assert dpg.get_item_configuration("shp_add_election_btn")["enabled"]

        dialog._on_add_election()
        assert len(dialog._election_active) == 2
        assert not dpg.get_item_configuration("shp_add_election_btn")["enabled"]
        dialog._on_add_election()                         # the cap is two
        assert len(dialog._election_active) == 2

        first, second = dialog._election_active
        # A second row with no columns is refused...
        dialog._on_confirm_click()
        assert "DEM and a GOP" in dpg.get_value(dialog._confirm_err)
        dpg.set_value(f"shp_elec_{second}_dem", "VAP_BLACK")
        dpg.set_value(f"shp_elec_{second}_gop", "VAP_WHITE")
        # ... as are missing years, and equal ones.
        dialog._on_confirm_click()
        assert "year" in dpg.get_value(dialog._confirm_err)
        dpg.set_value(f"shp_elec_{first}_year", "2024")
        dpg.set_value(f"shp_elec_{second}_year", "2024")
        dialog._on_confirm_click()
        assert "different years" in dpg.get_value(dialog._confirm_err)
        assert not confirmed

        dpg.set_value(f"shp_elec_{second}_year", "2020")
        dialog._on_confirm_click()
        assert len(confirmed) == 1
        assert confirmed[0].elections == [("DEM", "REP"),
                                          ("VAP_BLACK", "VAP_WHITE")]
        assert confirmed[0].election_years == [2024, 2020]

        # Removing a row frees the slot again.
        dialog._on_remove_election(None, None, second)
        assert dpg.get_item_configuration("shp_add_election_btn")["enabled"]
        # One election, no year: confirmed as it always was.
        dpg.set_value(f"shp_elec_{first}_year", "")
        dialog._on_confirm_click()
        assert confirmed[-1].elections == [("DEM", "REP")]
        assert confirmed[-1].election_years == []
    finally:
        dialog._confirm_cb = original
        dpg.configure_item("shp_dialog", show=False)
        app.run_frame()


# ── Partisanship Settings: Trend ─────────────────────────────────────────────

def test_two_elections_show_the_trend_group_with_its_defaults(second_election):
    app = second_election
    assert dpg.get_item_configuration("trend_group")["show"]
    assert dpg.get_value(app._trend_enabled) is True
    assert dpg.get_value(app._trend_target_year) == 2026
    assert dpg.get_value(app._trend_half_life) == "4"
    base = app._trend_base()
    assert dpg.get_value(app._trend_statewide) == pytest.approx(
        0.5 * (base.v_old + base.v_new), abs=1e-4)
    assert "2020" in dpg.get_value(app._trend_note)

    cfg = app._build_score_config()
    assert (cfg.trend_enabled, cfg.trend_target_year, cfg.trend_half_life) == (
        True, 2026, 4.0)
    assert app.runner.score_kwargs(14, 0.045, cfg)["trend"].target_year == 2026


def test_the_half_life_box_reads_zero_none_and_blank(second_election):
    app = second_election
    for text, expected in (("0", 0.0), ("none", None), ("", None), ("7.5", 7.5)):
        dpg.set_value(app._trend_half_life, text)
        app._on_trend_half_life()
        assert app._build_score_config().trend_half_life == expected
    # Something that is not a half-life keeps the last one that was.
    dpg.set_value(app._trend_half_life, "soon")
    app._on_trend_half_life()
    assert app._build_score_config().trend_half_life == 7.5
    dpg.set_value(app._trend_half_life, "4")
    app._on_trend_half_life()


def test_switching_trend_off_scores_the_newer_election(second_election):
    app = second_election
    dpg.set_value(app._trend_enabled, False)
    try:
        cfg = app._build_score_config()
        assert cfg.trend_enabled is False
        kwargs = app.runner.score_kwargs(14, 0.045, cfg)
        assert kwargs["trend"] is None
        assert kwargs["dem_votes"] is app.runner.election_arrays[1][0]
    finally:
        dpg.set_value(app._trend_enabled, True)


def test_the_target_year_cannot_precede_the_newer_election(second_election):
    app = second_election
    dpg.set_value(app._trend_target_year, 2010)
    app._on_trend_change()
    assert dpg.get_value(app._trend_target_year) == 2024
    dpg.set_value(app._trend_target_year, 2026)
    app._on_trend_change()


# ── Display ──────────────────────────────────────────────────────────────────

def test_the_selectors_choose_older_newer_or_projected(second_election):
    app = second_election
    runner, mv = app.runner, app.map_view
    plan = _plan(app)
    assert dpg.get_item_configuration(app._trend_map_combo)["show"]
    assert dpg.get_item_configuration(app._trend_win_combo)["show"]
    assert dpg.get_value(app._trend_map_combo) == "Projected"

    table = TR.district_trend(plan, 14, app._trend_now())
    for label, key in (("Older", "share_older"), ("Newer", "share_newer"),
                       ("Projected", "share_projected")):
        dpg.set_value(app._trend_map_combo, label)
        app._on_trend_map_view()
        view = label.lower()
        np.testing.assert_allclose(app._view_shares(view, plan, 14), table[key],
                                   atol=1e-12)
        # The map tallies the matching election, with the projection on top
        # only for Projected.
        which = "older" if view == "older" else "newer"
        assert mv._dem_votes is runner.election_named(which)[0]
        assert (mv.partisan_trend is not None) == (view == "projected")
        # ... and paints: each fill builds a colour per precinct.
        assert mv._build_district_partisan_lut(plan, 14).shape[0] == len(plan) + 1
        assert mv._build_partisan_lut().shape[0] == len(plan) + 1

    dpg.set_value(app._trend_win_combo, "Older")
    app._on_trend_win_view()
    assert app._trend_view_win == "older" and app._trend_view_map == "projected"
    dpg.set_value(app._trend_win_combo, "Projected")
    app._on_trend_win_view()

    # The three views differ on this map, so the selector is not decorative.
    assert not np.allclose(table["share_older"], table["share_newer"])
    assert not np.allclose(table["share_newer"], table["share_projected"])


def test_district_info_gains_the_four_trend_columns(second_election):
    app = second_election
    plan = _plan(app)
    dpg.configure_item("panel_district_info", show=True)
    try:
        app.state.update(initial_assignment=None, district_label_map=None)
        for _ in range(4):                       # a window is live a frame late
            app._dist_info_last_iter = -1
            app.run_frame()
        assert app._dist_trend_shown
        table = TR.district_trend(plan, 14, app._trend_now())
        assert dpg.get_value("di_r0_share_projected") == (
            f"{table['share_projected'][0] * 100:.1f}%")
        assert dpg.get_value("di_r0_trend_per_year") == (
            f"{table['trend_per_year'][0] * 100:+.2f}")
        # Dem % stays the newer election's.
        assert dpg.get_value("di_r0_demp") == f"{table['share_newer'][0] * 100:.1f}%"
    finally:
        dpg.configure_item("panel_district_info", show=False)


def test_exports_carry_the_trend_columns(second_election, tmp_path):
    import pandas as pd

    app = second_election
    _plan(app)
    app._do_export_to_path(tmp_path / "plan.csv")
    app._do_export_metrics_to_path(tmp_path / "metrics.csv")
    columns = ["share_older", "share_newer", "share_projected", "trend_per_year"]
    assert set(columns) <= set(pd.read_csv(tmp_path / "plan.csv").columns)
    assert set(columns) <= set(pd.read_csv(tmp_path / "metrics.csv").columns)


# ── Presets and history ──────────────────────────────────────────────────────

def test_a_preset_round_trips_the_trend_group_not_the_columns(second_election):
    app = second_election
    dpg.set_value(app._trend_enabled, False)
    dpg.set_value(app._trend_target_year, 2032)
    dpg.set_value(app._trend_half_life, "none")
    dpg.set_value(app._trend_statewide, 0.512)
    preset = app._preset_from_widgets()
    assert preset["trend"] == {"enabled": False, "target_year": 2032,
                               "half_life": 4.0, "fade": False,
                               "statewide_share": 0.512}
    assert not any("elections" in section or "year" in key
                   for section, body in preset.items() for key in body
                   if (section, key) != ("trend", "target_year"))

    app._apply_preset({"trend": {"enabled": True, "target_year": 0,
                                 "half_life": 2.0, "fade": True,
                                 "statewide_share": 0.0}})
    # 0 means "this map's default".
    assert dpg.get_value(app._trend_enabled) is True
    assert dpg.get_value(app._trend_target_year) == 2026
    assert dpg.get_value(app._trend_half_life) == "2"
    assert dpg.get_value(app._trend_statewide) > 0.3

    app._apply_preset(preset)
    cfg = app._build_score_config()
    assert (cfg.trend_enabled, cfg.trend_target_year, cfg.trend_half_life,
            cfg.trend_statewide_share) == (False, 2032, None, 0.512)
    from mosaic.presets import default_preset
    app._apply_preset(default_preset())


def test_a_snapshot_records_both_elections_years_and_trend(second_election):
    from mosaic.io.inspect import ShapefileConfig

    app = second_election
    app._loaded_config = ShapefileConfig(
        pop_col="POP", id_col="GEOID20", county_col="CTY",
        elections=[("DEM20", "REP20"), ("DEM", "REP")],
        election_years=[2020, 2024])
    config = app._snapshot_config()
    columns = config["shapefile"]["config"]
    assert columns["elections"] == [["DEM20", "REP20"], ["DEM", "REP"]]
    assert columns["election_years"] == [2020, 2024]
    assert config["preset"]["trend"]["target_year"] == 2026
    assert config["preset"]["trend"]["enabled"] is True
    # And the stored selection restores to the same two dated elections.
    back = app._shapefile_config_from_json(columns)
    assert back.elections == app._loaded_config.elections
    assert back.election_years == [2020, 2024]
