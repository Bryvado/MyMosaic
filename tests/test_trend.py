"""Two-election trend scoring.

The arithmetic (``mosaic.scoring.trend``), its use by ``score_plan``, the
loading of a second election, and the settings/exports around it. The first
group of tests is the promise that matters most: with one election loaded,
nothing about scoring changes.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.scoring import trend as TR
from mosaic.scoring.partisan import (
    district_dem_shares,
    k_to_sigma,
    p_win_gaussian,
)
from mosaic.scoring.score import ScoreConfig, score_plan

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"
K, TOL = 14, 0.045

# Every partisan score on, so a difference anywhere shows in the total.
PARTISAN = dict(
    weight_cut_edges=1.0, weight_mean_median=5.0, weight_efficiency_gap=5.0,
    weight_dem_seats=10.0, weight_partisan_bias=5.0, weight_partisan_gini=5.0,
    weight_holistic_proportionality=10.0, weight_holistic_competitiveness=10.0,
    weight_majority_chance_dem=5.0, weight_hinge=5.0, hinge_threshold=6,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _load(elections, years=(), mutate=None):
    pytest.importorskip("geopandas")
    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    inspection = inspect_shapefile(str(SHAPEFILE))
    if mutate is not None:
        mutate(inspection.gdf)
    dem, gop = inspection.hint_election
    names = {"new": (dem, gop), "old": ("DEM_OLD", "REP_OLD")}
    config = ShapefileConfig(
        pop_col=inspection.hint_pop_col, id_col=inspection.hint_id_col,
        county_col=inspection.hint_county_col,
        elections=[names[e] for e in elections], election_years=list(years),
        demographics=inspection.hint_race)
    state = SharedState()
    runner = AlgorithmRunner(state)
    assert runner.complete_load(inspection, config), state.error_message
    return runner


def _older_election(gdf):
    """A second, earlier election: lower turnout, a statewide swing, and a
    local drift that differs by precinct."""
    rng = np.random.default_rng(7)
    total = gdf["DEM"] + gdf["REP"]
    share = np.clip(gdf["DEM"] / total.clip(lower=1)
                    + rng.normal(0.02, 0.03, len(gdf)), 0.01, 0.99)
    old_total = np.round(total * rng.uniform(0.7, 0.95, len(gdf)))
    gdf["DEM_OLD"] = np.round(old_total * share).astype("int64")
    gdf["REP_OLD"] = (old_total - gdf["DEM_OLD"]).astype("int64")


def _same_election(gdf):
    gdf["DEM_OLD"] = gdf["DEM"]
    gdf["REP_OLD"] = gdf["REP"]


@pytest.fixture(scope="module")
def one():
    return _load(["new"])


@pytest.fixture(scope="module")
def two():
    # Listed newer-first on purpose: the year, not the row order, decides.
    return _load(["new", "old"], [2024, 2020], _older_election)


@pytest.fixture(scope="module")
def twins():
    return _load(["old", "new"], [2020, 2024], _same_election)


@pytest.fixture(scope="module")
def plan(one):
    from mosaic.recom import create_initial_partition
    assignment = create_initial_partition(
        one.graph, one.populations, K, TOL, seed=3)
    assert assignment is not None
    return assignment.astype(np.int32)


def _score(runner, plan, cfg):
    return score_plan(runner.graph_ctx.compute_cut_edges(plan), cfg,
                      assignment=plan, **runner.score_kwargs(K, TOL, cfg))


def _shares(runner, plan, which):
    return district_dem_shares(plan, *runner.election_named(which), K)


# ── The arithmetic ───────────────────────────────────────────────────────────

def test_horizon_fades_with_the_half_life():
    assert TR.horizon(6, None) == 6.0                 # no fade: straight line
    assert TR.horizon(6, 0.0) == 0.0                  # no trend
    assert TR.horizon(0, 4.0) == 0.0                  # target is the newer year
    h = TR.horizon(4, 4.0)                            # one half-life ahead
    assert h == pytest.approx(4.0 / math.log(2.0) * 0.5)
    assert 0.0 < TR.horizon(2, 4.0) < 2.0
    # A long half-life approaches the straight line, never passing it.
    assert TR.horizon(2, 1e6) == pytest.approx(2.0, rel=1e-5)
    # However far ahead, a fading trend carries at most h / ln 2 years.
    assert TR.horizon(1e6, 4.0) == pytest.approx(4.0 / math.log(2.0))


def test_half_life_is_read_as_typed():
    assert TR.parse_half_life("") is None
    assert TR.parse_half_life("  None ") is None
    assert TR.parse_half_life("0") == 0.0
    assert TR.parse_half_life("4.5") == 4.5
    for bad in ("-1", "abc", "nan", "inf"):
        with pytest.raises(ValueError):
            TR.parse_half_life(bad)
    assert TR.format_half_life(None) == "none"
    assert TR.format_half_life(4.0) == "4"


def test_the_later_year_is_the_newer_election():
    assert TR.election_order([2020, 2024]) == (0, 1)
    assert TR.election_order([2024, 2020]) == (1, 0)
    assert TR.election_order([2024, 2024]) is None
    assert TR.election_order([2024, None]) is None
    assert TR.election_order([2024]) is None


# ── One election: nothing changes ────────────────────────────────────────────

def test_one_election_scores_exactly_as_before(one, plan):
    """The single-election call, spelled out the way it was before trend
    existed, against the call the runner now makes."""
    cfg = ScoreConfig(**PARTISAN)
    kwargs = one.score_kwargs(K, TOL, cfg)
    assert kwargs["trend"] is None
    dem, gop = one.election_arrays[0]
    assert kwargs["dem_votes"] is dem and kwargs["gop_votes"] is gop

    legacy = dict(kwargs)
    del legacy["trend"]
    cuts = one.graph_ctx.compute_cut_edges(plan)
    before = score_plan(cuts, cfg, assignment=plan, **legacy)
    after = score_plan(cuts, cfg, assignment=plan, **kwargs)
    assert after == before                      # every field, bit for bit


def test_trend_settings_are_inert_with_one_election(one, plan):
    base = _score(one, plan, ScoreConfig(**PARTISAN))
    for change in (dict(trend_enabled=False), dict(trend_half_life=None),
                   dict(trend_half_life=0.0), dict(trend_target_year=2040),
                   dict(trend_statewide_share=0.6)):
        assert _score(one, plan, ScoreConfig(**PARTISAN, **change)) == base
    assert one.election_roles() is None
    assert one.trend_data(ScoreConfig()) is None


def test_two_elections_with_trend_off_score_the_newer_one(one, two, plan):
    """Trend off is the single-election path on the newer election, which here
    is the very election `one` has."""
    cfg = ScoreConfig(**PARTISAN, trend_enabled=False)
    assert two.score_kwargs(K, TOL, cfg)["trend"] is None
    assert _score(two, plan, cfg) == _score(one, plan, ScoreConfig(**PARTISAN))


# ── Two elections: the projection ────────────────────────────────────────────

def test_defaults_are_two_years_on_and_the_mean_statewide_share(two):
    trend = two.trend_data(ScoreConfig())
    assert (trend.year_old, trend.year_new) == (2020, 2024)
    assert trend.target_year == 2026
    assert trend.half_life == 4.0
    assert trend.v_target == pytest.approx(0.5 * (trend.v_old + trend.v_new))
    dem, gop = two.election_named("newer")
    assert trend.v_new == pytest.approx(dem.sum() / (dem.sum() + gop.sum()))
    # The newer election is the primary one, whatever order the rows were in.
    assert two.primary_election()[0] is two.election_arrays[0][0]
    assert two.election_named("older")[0] is two.election_arrays[1][0]


def test_identical_elections_project_the_share_shifted_to_the_target(twins, plan):
    """No lean moved between the two, so there is no trend: the projection is
    the single-election share moved by (V_target - V), for every half-life."""
    shares, _ = _shares(twins, plan, "newer")
    for half_life in (4.0, 0.0, None):
        cfg = ScoreConfig(trend_statewide_share=0.53, trend_target_year=2030,
                          trend_half_life=half_life)
        trend = twins.trend_data(cfg)
        table = TR.district_trend(plan, K, trend)
        np.testing.assert_allclose(table["trend_per_year"], 0.0, atol=1e-15)
        np.testing.assert_allclose(
            table["share_projected"],
            np.clip(shares + (0.53 - trend.v_new), 0.0, 1.0), atol=1e-15)

    # With the default target share (the mean of two equal shares, i.e. V
    # itself) the projection is the single-election share.
    trend = twins.trend_data(ScoreConfig())
    assert trend.v_target == pytest.approx(trend.v_new)
    np.testing.assert_allclose(
        TR.district_trend(plan, K, trend)["share_projected"], shares, atol=1e-15)


def test_half_life_zero_is_the_newer_lean_at_the_target_share(two, plan):
    cfg = ScoreConfig(trend_half_life=0.0, trend_statewide_share=0.51)
    trend = two.trend_data(cfg)
    assert trend.horizon == 0.0
    s_new, _ = _shares(two, plan, "newer")
    np.testing.assert_allclose(
        TR.district_trend(plan, K, trend)["share_projected"],
        np.clip(0.51 + (s_new - trend.v_new), 0.0, 1.0), atol=1e-15)


def test_no_fade_is_the_straight_line(two, plan):
    cfg = ScoreConfig(trend_half_life=None, trend_target_year=2030,
                      trend_statewide_share=0.51)
    trend = two.trend_data(cfg)
    assert trend.horizon == 6.0
    s_new, _ = _shares(two, plan, "newer")
    s_old, _ = _shares(two, plan, "older")
    lean_new, lean_old = s_new - trend.v_new, s_old - trend.v_old
    slope = (lean_new - lean_old) / 4.0
    table = TR.district_trend(plan, K, trend)
    np.testing.assert_allclose(table["trend_per_year"], slope, atol=1e-15)
    np.testing.assert_allclose(
        table["share_projected"],
        np.clip(0.51 + lean_new + slope * 6.0, 0.0, 1.0), atol=1e-15)
    assert np.abs(slope).max() > 1e-4          # the fixture does have a trend

    # A fading trend lands between "no trend" and the straight line.
    faded = TR.district_trend(plan, K, two.trend_data(
        replace(cfg, trend_half_life=4.0)))["share_projected"]
    flat = TR.district_trend(plan, K, two.trend_data(
        replace(cfg, trend_half_life=0.0)))["share_projected"]
    lo = np.minimum(flat, table["share_projected"]) - 1e-12
    hi = np.maximum(flat, table["share_projected"]) + 1e-12
    assert np.all((faded >= lo) & (faded <= hi))


def test_lean_ignores_a_statewide_swing():
    """Every precinct moves by the same amount between the two elections: a
    swing, not a trend. Raw shares would call it a trend; lean does not."""
    n = 40
    total = np.full(n, 1000, dtype=np.int64)
    share_old = np.linspace(0.30, 0.70, n)
    dem_old = np.round(total * share_old).astype(np.int64)
    dem_new = dem_old + 40                       # +4 points everywhere
    trend = TR.resolve_trend(
        [(dem_old, total - dem_old), (dem_new, total - dem_new)], [2020, 2024],
        half_life=None, target_year=2032)
    table = TR.district_trend(np.arange(n) // 4, 10, trend)
    np.testing.assert_allclose(table["trend_per_year"], 0.0, atol=1e-12)


def test_districts_without_votes_do_not_invent_a_trend():
    dem_new, gop_new = np.array([60, 40, 0, 55]), np.array([40, 60, 0, 45])
    dem_old, gop_old = np.array([50, 50, 10, 0]), np.array([50, 50, 10, 0])
    trend = TR.resolve_trend([(dem_old, gop_old), (dem_new, gop_new)],
                             [2020, 2024], half_life=None)
    table = TR.district_trend(np.arange(4), 4, trend)
    assert table["share_projected"][2] == 0.5    # no newer votes: no data
    assert table["trend_per_year"][2] == 0.0
    assert table["trend_per_year"][3] == 0.0     # no older votes: no trend
    assert table["share_projected"][3] == pytest.approx(
        trend.v_target + 0.55 - trend.v_new)


# ── Scoring ──────────────────────────────────────────────────────────────────

def test_every_partisan_score_reads_the_projected_share(two, plan):
    """score_plan with trend on equals score_plan handed the projected shares
    directly: same scorers, same turnout weights, different share."""
    cfg = ScoreConfig(**PARTISAN, trend_half_life=None, trend_target_year=2030)
    kwargs = two.score_kwargs(K, TOL, cfg)
    trend = kwargs["trend"]
    assert trend is not None
    scored = _score(two, plan, cfg)

    projected = TR.district_trend(plan, K, trend)["share_projected"]
    sigma = math.sqrt(cfg.election_swing_sigma ** 2
                      + k_to_sigma(cfg.election_win_prob_at_55) ** 2)
    assert scored.dem_seats == pytest.approx(
        float(p_win_gaussian(projected, sigma).sum()), abs=1e-12)
    ordered = np.sort(projected)
    assert scored.mean_median == pytest.approx(
        projected.mean() - 0.5 * (ordered[K // 2 - 1] + ordered[K // 2]),
        abs=1e-12)

    # And it differs from the newer election alone, in every partisan field.
    newer = _score(two, plan, replace(cfg, trend_enabled=False))
    for name in ("mean_median", "efficiency_gap", "dem_seats", "partisan_bias",
                 "partisan_gini", "holistic_proportionality",
                 "holistic_competitiveness", "majority_chance_dem",
                 "hinge_chance"):
        assert getattr(scored, name) != getattr(newer, name), name
    # Nothing that is not partisan moved.
    assert scored.cut_edges == newer.cut_edges


def test_directions_and_weights_work_on_the_projection(two, plan):
    base = dict(trend_half_life=None, trend_target_year=2030)
    dem = _score(two, plan, ScoreConfig(weight_dem_seats=10.0, **base))
    rep = _score(two, plan, ScoreConfig(weight_dem_seats=10.0,
                                        dem_seats_favor_dem=False, **base))
    assert dem.dem_seats == rep.dem_seats
    assert dem.dem_seats_penalty + rep.dem_seats_penalty == pytest.approx(100.0)
    heavy = _score(two, plan, ScoreConfig(weight_cut_edges=0.0,
                                          weight_dem_seats=20.0, **base))
    light = _score(two, plan, ScoreConfig(weight_cut_edges=0.0,
                                          weight_dem_seats=10.0, **base))
    assert heavy.total == pytest.approx(2.0 * light.total)


def test_a_two_election_run_completes_and_is_repeatable(two):
    from mosaic.gui.state import AlgorithmStatus
    from mosaic.recom.annealing import AnnealingConfig

    def run():
        state = two.state
        state.reset_run()
        state.update(
            num_districts=K, pop_tolerance=TOL, max_iterations=300, seed=11,
            shapefile_path=str(SHAPEFILE), score_config=ScoreConfig(**PARTISAN),
            annealing_config=AnnealingConfig(enabled=True),
            tolerance_ratchet_mode="off", tree_mode="compiled",
            county_bias_enabled=False, county_bias=1.0, n3_probability=0.0,
            n3_max_attempts_per_stage=20, flip_enabled=False, flip_midpoint=0.3,
            hot_start_assignment=None, hot_start_locked_districts=())
        two.run_algorithm()
        assert state.status is AlgorithmStatus.COMPLETED, state.error_message
        return state.best_assignment.copy(), state.best_score

    first, second = run(), run()
    assert first[1] == second[1]
    assert np.array_equal(first[0], second[0])


# ── Shapefile setup ──────────────────────────────────────────────────────────

def test_two_elections_need_columns_and_distinct_years():
    from mosaic.io.validate import check_elections
    assert check_elections([("D", "R", None)]) == []         # one: no year needed
    assert check_elections([("D", "R", 2020), ("D2", "R2", 2024)]) == []
    assert "year" in check_elections([("D", "R", 2020), ("D2", "R2", None)])[0]
    assert "different years" in check_elections(
        [("D", "R", 2024), ("D2", "R2", 2024)])[0]
    assert "DEM and a GOP" in check_elections(
        [("D", "R", 2020), ("D2", "", 2024)])[0]
    assert "same columns" in check_elections(
        [("D", "R", 2020), ("D", "R", 2024)])[0]
    assert check_elections([("D", "R", 1), ("D2", "R2", 2)]) != []
    assert "At most" in check_elections(
        [("a", "b", 1990), ("c", "d", 1994), ("e", "f", 1998)])[0]


def test_years_travel_with_the_column_selection():
    from mosaic.gui.app.menu_mixin import MenuMixin
    from mosaic.io.inspect import ShapefileConfig

    two = ShapefileConfig(pop_col="POP", id_col="ID",
                          elections=[("D20", "R20"), ("D24", "R24")],
                          election_years=[2020, 2024])
    stored = MenuMixin._shapefile_config_json(two)
    assert stored["election_years"] == [2020, 2024]
    back = MenuMixin._shapefile_config_from_json(stored)
    assert back.elections == two.elections
    assert back.election_years == [2020, 2024]

    # One election with no year: the stored entry is what it always was.
    single = ShapefileConfig(pop_col="POP", id_col="ID", elections=[("D", "R")])
    stored = MenuMixin._shapefile_config_json(single)
    assert "election_years" not in stored
    assert MenuMixin._shapefile_config_from_json(stored).election_years == []


# ── Presets ──────────────────────────────────────────────────────────────────

def test_presets_carry_trend_settings_and_no_columns():
    from mosaic import presets as P

    preset = P.default_preset()
    assert preset["trend"] == {"enabled": True, "target_year": 0,
                               "half_life": 4.0, "fade": True,
                               "statewide_share": 0.0}
    cfg = P.to_score_config(preset)
    assert (cfg.trend_enabled, cfg.trend_target_year, cfg.trend_half_life,
            cfg.trend_statewide_share) == (True, None, 4.0, None)

    preset["trend"].update(enabled=False, target_year=2030, fade=False,
                           statewide_share=0.512)
    parsed, warnings = P.parse_preset(
        P.tomllib.loads(P.dumps_preset(preset)))
    assert not warnings and parsed["trend"] == preset["trend"]
    cfg = P.to_score_config(parsed)
    assert (cfg.trend_enabled, cfg.trend_target_year, cfg.trend_half_life,
            cfg.trend_statewide_share) == (False, 2030, None, 0.512)
    text = P.dumps_preset(preset)
    assert "elections" not in text and "year =" not in text.replace(
        "target_year =", "")

    # A preset written before trend existed loads with the defaults.
    old = {k: v for k, v in preset.items() if k != "trend"}
    assert P.validate_preset(old)["trend"] == P.default_preset()["trend"]
    with pytest.raises(ValueError):
        P.validate_preset({**preset, "trend": {"statewide_share": 1.5}})


# ── Exports ──────────────────────────────────────────────────────────────────

_TREND_COLUMNS = ["share_older", "share_newer", "share_projected",
                  "trend_per_year"]


def test_exports_add_the_trend_columns(two, plan, tmp_path):
    from mosaic.io import save_assignments, save_metrics

    trend = two.trend_data(ScoreConfig())
    table = TR.district_trend(plan, K, trend)
    dem, gop = two.primary_election()

    save_metrics(plan, tmp_path / "metrics.csv", populations=two.populations,
                 ideal_pop=float(two.populations.sum()) / K,
                 dem_votes=dem, gop_votes=gop, trend=trend)
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert len(metrics) == K
    for column in _TREND_COLUMNS:
        np.testing.assert_allclose(metrics[column], table[column], atol=1e-6)
    # dem_pct stays the newer election's.
    np.testing.assert_allclose(metrics["dem_pct"],
                               table["share_newer"] * 100.0, atol=0.01)

    save_assignments(plan, tmp_path / "plan.csv", trend=trend)
    rows = pd.read_csv(tmp_path / "plan.csv")
    assert len(rows) == len(plan)
    assert list(rows.columns[:2]) == ["precinct_id", "district"]
    for column in _TREND_COLUMNS:
        np.testing.assert_allclose(rows[column], table[column][plan], atol=1e-6)


def test_one_election_exports_are_unchanged(one, plan, tmp_path):
    from mosaic.io import save_assignments, save_metrics

    dem, gop = one.primary_election()
    save_metrics(plan, tmp_path / "metrics.csv", populations=one.populations,
                 ideal_pop=float(one.populations.sum()) / K,
                 dem_votes=dem, gop_votes=gop, trend=one.trend_data(ScoreConfig()))
    save_assignments(plan, tmp_path / "plan.csv",
                     trend=one.trend_data(ScoreConfig()))
    assert not set(_TREND_COLUMNS) & set(pd.read_csv(tmp_path / "metrics.csv"))
    assert list(pd.read_csv(tmp_path / "plan.csv").columns) == [
        "precinct_id", "district"]
