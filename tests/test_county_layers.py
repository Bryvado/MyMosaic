"""County layers on the map: Excess splits and County rule.

The counts (mosaic.excess_splits) against brute force and against the county
rule option's own V; the offending pieces; the drawing; and that neither
layer nor its view changes a seeded run.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import geopandas as gpd
import numpy as np
import pytest

from mosaic import county_rule as CR
from mosaic.excess_splits import EXCESS_BINS, CountyTally, count_bin
from mosaic.gui.map_view import MapView
from mosaic.gui.state import AlgorithmStatus

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


# ── Brute force ──────────────────────────────────────────────────────────────

def _pieces(assignment, counties, pops):
    """{county: {district: population}}, precinct by precinct."""
    out: dict = {}
    for d, c, p in zip(assignment.tolist(), counties.tolist(), pops.tolist()):
        if p > 0:
            out.setdefault(c, {}).setdefault(d, 0.0)
            out[c][d] += p
    return out


def brute_excess(assignment, counties, pops, k):
    ideal = pops.sum() / k
    county_pop = {c: pops[counties == c].sum() for c in set(counties.tolist())}
    pieces = _pieces(assignment, counties, pops)
    return {c: max(0, len(pieces.get(c, {})) - math.ceil(county_pop[c] / ideal))
            for c in county_pop}


TOL = 0.05


def brute_violations(assignment, counties, pops, k, t=TOL):
    ideal = pops.sum() / k
    pieces = _pieces(assignment, counties, pops)
    spans = {}                                  # district -> counties it touches
    for c, ds in pieces.items():
        for d in ds:
            spans.setdefault(d, set()).add(c)
    out = {}
    for c in set(counties.tolist()):
        r = pops[counties == c].sum() / ideal
        ds = pieces.get(c, {})
        inside = sum(1 for d in ds if spans[d] == {c})
        crossing = len(ds) - inside
        f = [n for n in range(1, int(2 * r) + 3)
             if n * (1 - t) <= r <= n * (1 + t)]
        if f:                                   # exact fit
            out[c] = min(max(0, n - inside) + crossing for n in f)
        elif r < 1:                             # small
            out[c] = max(0, len(ds) - 1)
        else:                                   # surplus
            out[c] = (max(0, math.floor(r) - inside)
                      + max(0, crossing - 1))
    return out


def _random_plans(seed, n=500, counties=25, k=9, count=25):
    rng = np.random.default_rng(seed)
    co = rng.integers(0, counties, n).astype(np.int32)
    pops = rng.integers(0, 2000, n).astype(np.float64)
    pops[rng.random(n) < 0.05] = 0                  # a few empty precincts
    plans = []
    plan = rng.integers(0, k, n).astype(np.int32)
    for _ in range(count):
        # Mostly small moves, so the tally is advanced, not rebuilt.
        moved = rng.random(n) < rng.choice([0.01, 0.1, 1.0])
        plan = plan.copy()
        plan[moved] = rng.integers(0, k, moved.sum())
        plans.append(plan)
    return co, pops, k, plans


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_excess_matches_a_brute_force_count(seed):
    co, pops, k, plans = _random_plans(seed)
    tally = CountyTally(co, pops)
    for plan in plans:
        tally.update(plan, k)
        want = brute_excess(plan, co, pops, k)
        got = {c: int(tally.excess[c]) for c in want}
        assert got == want


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_violations_match_brute_force_and_the_rule_options_v(seed):
    co, pops, k, plans = _random_plans(seed, counties=12, k=6)
    tally = CountyTally(co, pops)
    for i, plan in enumerate(plans):
        t = (0.01, 0.05, 0.10)[i % 3]           # the legal variation can change too
        tally.update(plan, k, t)
        want = brute_violations(plan, co, pops, k, t)
        assert {c: int(tally.violations[c]) for c in want} == want
        ideal = pops.sum() / k
        assert tally.V == sum(want.values())
        # The V the Texas House county rule option enforces.
        assert tally.V == CR.count_violations(plan, co, pops, k, ideal, t)
        assert tally.V == CR.brute_force_violations(plan, co, pops, ideal, t)


def test_a_plan_of_whole_counties_has_no_excess_or_violations():
    co = np.repeat(np.arange(6, dtype=np.int32), 10)
    pops = np.full(60, 100.0)
    tally = CountyTally(co, pops).update(co % 3, 3, TOL)
    assert tally.excess.sum() == 0 and tally.V == 0
    assert tally.excess_rows() == [] and tally.rule_rows() == []


def test_counts_are_binned_by_the_one_constant():
    assert [label for _low, label, _rgb in EXCESS_BINS] == ["1", "2", "3+"]
    assert count_bin([0, 1, 2, 3, 7]).tolist() == [-1, 0, 1, 2, 2]


def test_excess_view_rows_sort_by_excess_then_population():
    co = np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
    pops = np.array([10, 10, 10, 50, 50, 50, 1, 1], dtype=np.float64)
    plan = np.array([0, 1, 2, 0, 1, 2, 0, 1], dtype=np.int32)
    tally = CountyTally(co, pops).update(plan, 3)
    # Ideal 64: counties 0 and 2 may touch 1, county 1 (150) may touch 3.
    assert [(r["county"], r["excess"]) for r in tally.excess_rows()] == [(0, 2), (2, 1)]


# ── Offending pieces ─────────────────────────────────────────────────────────

def _move_pieces(plan, co, tally, county):
    """Hand every offending piece of ``county`` to its biggest kept piece."""
    pieces = tally.pieces()[county]
    keep = [d for d in np.flatnonzero(tally.piece_pop[county] > 0) if not pieces[d]]
    target = max(keep, key=lambda d: tally.piece_pop[county, d])
    out = plan.copy()
    out[(co == county) & pieces[plan]] = target
    return out


def test_moving_a_small_countys_offending_pieces_clears_it():
    # County 0 (pop 60, ideal 100): split three ways, 30 / 20 / 10.
    co = np.array([0] * 6 + [1] * 14, dtype=np.int32)
    pops = np.full(20, 10.0)
    plan = np.array([0, 0, 0, 1, 1, 2] + [1] * 7 + [2] * 7, dtype=np.int32)
    tally = CountyTally(co, pops).update(plan, 2, TOL)
    assert tally.violations[0] == 2
    assert sorted(np.flatnonzero(tally.pieces()[0])) == [1, 2]   # all but the biggest
    fixed = _move_pieces(plan, co, tally, 0)
    assert CountyTally(co, pops).update(fixed, 3, TOL).violations[0] == 0


def test_moving_a_large_countys_offending_pieces_clears_it():
    """County 0 holds 250 of 660 people in 7 districts (r = 2.65, a surplus
    county at 5%: entitled to 2 whole districts, and one may cross its line).
    Districts 0 and 1 sit wholly inside; 2, 3 and 4 cross it with small
    pieces: crossing 3, so V = 2."""
    co_parts, plan_parts = [], []

    def put(county, district, people):
        co_parts.extend([county] * people)
        plan_parts.extend([district] * people)

    put(0, 0, 100)
    put(0, 1, 100)
    put(0, 2, 30)
    put(0, 3, 12)
    put(0, 4, 8)
    for d in (2, 3, 4):
        put(1 + d, d, 70)               # the rest of each crossing district
    put(5, 5, 100)
    put(6, 6, 100)
    co = np.array(co_parts, dtype=np.int32)
    plan = np.array(plan_parts, dtype=np.int32)
    pops = np.ones(len(co))
    k = 7
    tally = CountyTally(co, pops).update(plan, k, TOL)
    assert tally.rule.kind[0] == CR.SURPLUS and tally.rule.need[0] == 2
    assert tally.violations[0] == 2
    # Every crossing piece but the largest crossing one (2).
    assert sorted(np.flatnonzero(tally.pieces()[0])) == [3, 4]
    rows = {r["county"]: r for r in tally.rule_rows()}
    assert [d for d, _pop in rows[0]["pieces"]] == [3, 4]
    assert rows[0]["class"] == "Surplus"
    fixed = _move_pieces(plan, co, tally, 0)
    assert CountyTally(co, pops).update(fixed, k, TOL).violations[0] == 0


@pytest.mark.parametrize("seed", [6, 7])
def test_moving_offending_pieces_clears_every_small_county(seed):
    co, pops, k, plans = _random_plans(seed, counties=60, k=5, count=3)
    for plan in plans:
        tally = CountyTally(co, pops).update(plan, k, TOL)
        small = [c for c in range(60) if tally.rule.kind[c] == CR.SMALL
                 and tally.violations[c] > 0]
        assert small
        for c in small[:5]:
            fixed = _move_pieces(plan, co, tally, c)
            assert CountyTally(co, pops).update(fixed, k, TOL).violations[c] == 0


# ── On the map ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def view():
    gdf = gpd.read_file(SHAPEFILE)
    _, co = np.unique(gdf["CTY"].values, return_inverse=True)
    co = co.astype(np.int32)
    pops = np.ones(len(gdf))
    mv = MapView("unused", 500, 250)
    assert mv.load(gdf, county_array=co)
    tally = CountyTally(co, pops)
    mv.excess_source = lambda plan, k: tally.update(plan, k, TOL)
    return mv, co


def _frame(mv, plan, k, **flags):
    for name in ("excess_overlay", "rule_overlay"):
        setattr(mv, name, flags.get(name, False))
    try:
        return mv.compose_rgba(plan, k).astype(np.int32)
    finally:
        mv.excess_overlay = mv.rule_overlay = False


def _changed_outside_legend(a, b):
    diff = (a != b).any(axis=-1)
    h = diff.shape[0]
    diff[h - 110:, :260] = False            # the legend's corner
    return int(diff.sum())


@pytest.mark.parametrize("layer", ["excess_overlay", "rule_overlay"])
def test_a_layer_draws_nothing_when_every_county_is_within_its_allowance(view, layer):
    mv, co = view
    k = 5
    whole = (co % k).astype(np.int32)       # each county in one district
    plain = _frame(mv, whole, k)
    on = _frame(mv, whole, k, **{layer: True})
    assert _changed_outside_legend(plain, on) == 0
    assert (on != plain).any()              # the legend says total 0


@pytest.mark.parametrize("layer", ["excess_overlay", "rule_overlay"])
def test_a_layer_outlines_the_counties_it_counts(view, layer):
    mv, co = view
    k = 6
    bands = (np.arange(len(co)) * k // len(co)).astype(np.int32)
    plain = _frame(mv, bands, k)
    on = _frame(mv, bands, k, **{layer: True})
    assert _changed_outside_legend(plain, on) > 500
    reds = {rgb for _low, _label, rgb in EXCESS_BINS}
    painted = {tuple(px) for px in on[..., :3].reshape(-1, 3).tolist()} & reds
    assert painted                          # solid outline pixels in a bin red


def test_with_both_on_only_the_county_rule_is_drawn(view):
    mv, co = view
    k = 6
    bands = (np.arange(len(co)) * k // len(co)).astype(np.int32)
    rule = _frame(mv, bands, k, rule_overlay=True)
    both = _frame(mv, bands, k, rule_overlay=True, excess_overlay=True)
    assert _changed_outside_legend(rule, both) == 0
    assert (rule != both).any()             # the legend's note


def test_pieces_are_hatched_not_filled(view):
    mv, co = view
    k = 6
    bands = (np.arange(len(co)) * k // len(co)).astype(np.int32)
    tally = mv.excess_source(bands, k)
    pieces = tally.pieces()
    flagged = pieces[co, bands]
    assert flagged.any()
    plain = _frame(mv, bands, k)
    on = _frame(mv, bands, k, rule_overlay=True)
    pm = mv._pixel_map
    from scipy.ndimage import binary_erosion
    inside = binary_erosion((pm >= 0) & flagged[np.clip(pm, 0, None)],
                            iterations=4)
    assert inside.sum() > 200
    # Inside a piece, most pixels still show the district colour between the
    # stripes (2 of every 6 diagonals are hatched).
    kept = (on[inside] == plain[inside]).all(axis=-1).mean()
    assert 0.3 < kept < 0.95


def test_a_selected_district_is_outlined(view):
    mv, co = view
    k = 6
    bands = (np.arange(len(co)) * k // len(co)).astype(np.int32)
    plain = _frame(mv, bands, k)
    mv.selected_district = 2
    try:
        picked = _frame(mv, bands, k)
    finally:
        mv.selected_district = None
    assert ((picked[..., :3] == (0, 230, 255)).all(axis=-1)).sum() > 100
    assert ((plain[..., :3] == (0, 230, 255)).all(axis=-1)).sum() == 0


# ── In the app ───────────────────────────────────────────────────────────────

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


def test_the_controls_show_with_a_county_column_and_hide_without(loaded):
    app = loaded
    for item in (app._excess_overlay, app._rule_overlay,
                 app._panel_excess_item):
        assert dpg.is_item_shown(item)
    assert dpg.is_item_enabled(app._panel_rule_item)
    try:
        app._sync_excess_available(False)
        for item in (app._excess_overlay, app._rule_overlay,
                     app._panel_excess_item):
            assert not dpg.is_item_shown(item)
    finally:
        app._sync_excess_available(True)


def test_the_excess_view_lists_counties_and_zooms_to_one(loaded):
    from mosaic.recom import create_initial_partition
    app = loaded
    r = app.runner
    k = 14
    plan = create_initial_partition(r.graph, r.populations, k, 0.045,
                                    seed=3).astype(np.int32)
    saved = app.state.get("current_assignment", "num_districts")
    try:
        app.state.update(current_assignment=plan, num_districts=k)
        dpg.set_value(app._panel_excess_item, True)
        app._on_panel_excess_toggle()
        for _ in range(3):
            app.run_frame()
        app._excess_view_sig = None
        app._update_excess_view()
        want = brute_excess(plan, r.county_array, r.populations, k)
        flagged = sorted((c for c, e in want.items() if e),
                         key=lambda c: (-want[c], -r.populations[r.county_array == c].sum()))
        rows = dpg.get_item_children("excess_splits_table", 1)
        assert len(rows) == len(flagged) > 0
        first = dpg.get_item_children(rows[0], 1)
        assert dpg.get_item_label(first[0]) == r.county_names[flagged[0]]
        assert dpg.get_value(first[-1]) == str(want[flagged[0]])
        assert f"Total excess {sum(want.values())} " in dpg.get_value(
            app._excess_view_summary)
        # Clicking the row zooms the map to that county.
        before = app._map_viewport.bounds
        app._on_excess_row(first[0], None, flagged[0])
        after = app._map_viewport.bounds
        assert after != before and after[2] - after[0] < 1.0
    finally:
        app._map_viewport.fit()
        dpg.set_value(app._panel_excess_item, False)
        app._on_panel_excess_toggle()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])


def test_clicking_a_piece_outlines_its_district(loaded):
    app = loaded
    try:
        app._on_rule_piece(app._rule_overlay, None, 4)
        assert app.map_view.selected_district == 4
        app._on_rule_piece(app._rule_overlay, None, 4)
        assert app.map_view.selected_district is None
    finally:
        app.map_view.selected_district = None
        dpg.set_value(app._rule_overlay, False)


def _seeded_run(app, iterations=600):
    """A seeded run, with the interface's frames running beside it.

    The run is held at its first iteration while a frame draws the map, then
    let go with frames still running. Without the hold, a run that finishes
    between two frames -- 600 iterations can, when one frame is a slow draw
    -- is never drawn while in flight, and the layers go untested.
    """
    from mosaic.scoring import ScoreConfig
    state = app.state
    state.reset_run()
    state.update(
        num_districts=14, pop_tolerance=0.045, max_iterations=iterations,
        seed=11, shapefile_path=str(SHAPEFILE),
        score_config=ScoreConfig(weight_holistic_compactness=50.0),
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    # Pause as the first iteration asks for its controls: the run's own
    # thread, so no frame can fall between. (Pausing any earlier, while the
    # starting plan is drawn, would cancel the run instead.)
    take_control = state.take_control

    def pause_once():
        del state.take_control
        state.request_pause()
        return take_control()

    state.take_control = pause_once
    thread = threading.Thread(target=app.runner.run_algorithm, daemon=True)
    try:
        thread.start()
        assert _pump(app, lambda: state.status is AlgorithmStatus.PAUSED
                     or not thread.is_alive()), "the run never paused"
    finally:
        state.__dict__.pop("take_control", None)
    assert thread.is_alive(), state.error_message or "the run ended unpaused"
    # The redraw the runner asks for on its interval, asked for now: the
    # frame that takes it draws the plan in flight, layers and all.
    state.update(map_needs_update=True)
    assert _pump(app, lambda: not state.map_needs_update)
    state.request_resume()
    while thread.is_alive():
        app.run_frame()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    return (state.current_assignment.copy(), state.best_assignment.copy(),
            state.successful_steps, state.best_iteration)


@pytest.mark.parametrize("light", [False, True])
def test_the_layers_do_not_change_a_seeded_run(loaded, light):
    app = loaded
    was_light = app._light_rendering
    saved = app.state.get("current_assignment", "num_districts")
    app._set_light_rendering(light)
    try:
        off = _seeded_run(app)
        for chk in (app._excess_overlay, app._rule_overlay):
            dpg.set_value(chk, True)
        app._on_excess_overlay_toggle()
        app._on_rule_overlay_toggle()
        for item in (app._panel_excess_item, app._panel_rule_item):
            dpg.set_value(item, True)
        app._on_panel_excess_toggle()
        app._on_panel_rule_toggle()
        calls = []
        source = app._county_tally_for
        app.map_view.excess_source = lambda *a: calls.append(1) or source(*a)
        on = _seeded_run(app)
        assert calls, "the layers were never drawn during the run"
    finally:
        app.map_view.excess_source = app._county_tally_for
        for chk in (app._excess_overlay, app._rule_overlay):
            dpg.set_value(chk, False)
        app._on_excess_overlay_toggle()
        app._on_rule_overlay_toggle()
        for item in (app._panel_excess_item, app._panel_rule_item):
            dpg.set_value(item, False)
        app._on_panel_excess_toggle()
        app._on_panel_rule_toggle()
        app._set_light_rendering(was_light)
        # Leave the shared app as it was found, not holding a finished run.
        app.state.reset_run()
        app.state.update(current_assignment=saved[0], num_districts=saved[1])
    assert np.array_equal(off[0], on[0]), "the final plan changed"
    assert np.array_equal(off[1], on[1]), "the best plan changed"
    assert off[2:] == on[2:], "the accepted moves changed"


def test_a_run_not_started_from_the_controls_is_not_reweighted_to_them(loaded):
    """The cause of the seeded run above changing between two tries.

    A run driven directly is handed a ScoreConfig the controls do not show.
    The live-reweight tick used to read that difference as an edit and, once
    its debounce expired, switch the chain to the controls' weights -- at an
    iteration set by the wall clock, so the same seed gave different plans on
    a busy machine. Only an edit made during the run is published.
    """
    from mosaic.scoring import ScoreConfig
    app = loaded
    state = app.state
    status = state.status
    w = app._w_holistic_compactness
    weight = dpg.get_value(w)
    wait = app._REWEIGHT_DEBOUNCE + 0.05

    def tick_twice():
        app._tick_live_reweight()
        time.sleep(wait)
        app._tick_live_reweight()

    try:
        # Between runs the interface ticks with nothing in flight; start
        # from that, not from whatever the last test's run left behind.
        state.reset_run()
        state.update(status=AlgorithmStatus.IDLE)
        app._tick_live_reweight()
        state.update(score_config=ScoreConfig(weight_holistic_compactness=50.0),
                     status=AlgorithmStatus.RUNNING)
        assert app._build_score_config() != state.score_config
        tick_twice()
        assert state.pending_score_config is None, (
            "the controls' weights were pushed onto a run they did not start")
        # An edit made while the run is in flight is still published.
        dpg.set_value(w, weight + 7)
        tick_twice()
        tick_twice()
        pending = state.pending_score_config
        assert pending is not None, "an edit during the run was not published"
        assert pending == app._build_score_config()
    finally:
        dpg.set_value(w, weight)
        state.update(status=status)
        app._tick_live_reweight()
        state.reset_run()


def test_the_legend_and_views_are_opaque_in_light_rendering(loaded):
    app = loaded
    was_light = app._light_rendering
    app._set_light_rendering(True)
    try:
        # The legend is part of the map's image: opaque pixels.
        frame = app.map_view._last_rgba
        assert frame is None or (frame[..., 3] == 255).all()
        for name in ("dark", "light"):
            from mosaic.gui.theme import PALETTES
            assert PALETTES[name].window_bg[3] == 255
    finally:
        app._set_light_rendering(was_light)
