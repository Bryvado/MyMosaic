"""Wasserman rule 5: sub-unit (city / town) splits within counties.

A hand-counted synthetic grid with two counties and three sub-units, one of
which crosses the county line and so is two pieces; the incremental cache
against a full recompute after random moves; the score term, the compliance
row and its threshold, the geography test's rule 5 part and the guided
settings; and that a map with no sub-unit column scores exactly as before.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mosaic.rules import WASSERMAN, RuleSetRun
from mosaic.rules import guided as GU
from mosaic.rules.compliance import BestCompliantTracker, ComplianceEvaluator
from mosaic.rules.geography import GeographyTest, ProbeSummary, geography_test
from mosaic.scoring.score import ScoreConfig, score_plan
from mosaic.scoring.subunit_splits import (
    SubunitCache,
    build_subunit_data,
    min_districts,
    parse_subunits,
    piece_district_matrix,
    subunit_counts,
)
from mosaic.scoring.terms import TERM_KEYS, plan_terms

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"

# ── The synthetic grid ───────────────────────────────────────────────────────
#
#   4 x 3 units, i = 4 * row + col. Columns 0-1 are county A (0), 2-3 county
#   B (1).
#
#        A       |      B
#     0  1       |  2   3        Alpha = 0, 1, 2   (crosses the county line)
#     4  5       |  6   7        Beta  = 4, 5, 8, 9 (15 people each)
#     8  9       | 10  11        Gamma = 3, 7
#                                Delta = 10, 11 (no people)
#                                6 is in no sub-unit ("none")
#
#   Every other unit has 10 people: total 120, k = 3, I = 40, t = 0.1, so a
#   district holds at most 44 and
#     Alpha in A: 20 -> min_d 1     Alpha in B: 10 -> min_d 1
#     Beta  in A: 60 -> min_d ceil(60 / 44) = 2
#     Gamma in B: 20 -> min_d 1     Delta in B:  0 -> never counted

K = 3
TOL = 0.1
COUNTY = np.array([0, 0, 1, 1] * 3)
SUB_VALUES = ["Alpha", "Alpha", "Alpha", "Gamma",
              "Beta", "Beta", "none", "Gamma",
              "Beta", "Beta", "Delta", "Delta"]
POPS = np.array([10, 10, 10, 10,
                 15, 15, 10, 10,
                 15, 15, 0, 0], dtype=np.int64)


@pytest.fixture(scope="module")
def grid():
    ids, names = parse_subunits(SUB_VALUES)
    data = build_subunit_data(ids, POPS, POPS.sum() / K, TOL,
                              county_ids=COUNTY, subunit_names=names)
    return ids, names, data


def _piece(data, names, sub: str, county: int) -> int:
    s = names.index(sub)
    hit = np.flatnonzero((data.piece_subunit == s)
                         & (data.piece_county == county))
    assert len(hit) == 1
    return int(hit[0])


def test_parse_reads_none_empty_and_nan_as_no_sub_unit():
    ids, names = parse_subunits(["Ash", "none", "", None, float("nan"),
                                 " NONE ", "Ash", 7, 7.0, "Birch"])
    assert list(ids[[1, 2, 3, 4, 5]]) == [-1] * 5
    assert ids[0] == ids[6]
    # An integer column read with missing values comes back as floats.
    assert ids[7] == ids[8]
    assert names == ["7", "Ash", "Birch"]
    # A name column labels the sub-units; its blanks fall back to the value.
    ids2, labels = parse_subunits([1, 1, 2, "none"],
                                  names=["", "Ashville", None, "x"])
    assert labels == ["Ashville", "2"]
    assert ids2[3] == -1


def test_pieces_split_a_sub_unit_at_the_county_line(grid):
    ids, names, data = grid
    # Alpha is two pieces, one per county; four sub-units, five pieces.
    assert data.n_subunits == 4
    assert data.n_pieces == 5
    a_in_a = _piece(data, names, "Alpha", 0)
    a_in_b = _piece(data, names, "Alpha", 1)
    assert data.piece_pop[a_in_a] == 20 and data.piece_pop[a_in_b] == 10
    beta = _piece(data, names, "Beta", 0)
    assert data.min_d[beta] == 2
    assert data.min_d[a_in_a] == data.min_d[a_in_b] == 1
    # The unit in "none" belongs to no piece.
    assert data.piece_of[6] == -1


def test_min_d_matches_the_formula():
    ideal, t = 40.0, 0.1
    pops = np.array([0, 1, 44, 44.0001, 88, 89, 300])
    assert list(min_districts(pops, ideal, t)) == [1, 1, 1, 2, 2, 3, 7]


@pytest.mark.parametrize("assignment, touches, excess, split", [
    # Alpha-A in d0 and d1 (excess 1); Alpha-B, Beta (2 of its 2), Gamma
    # whole; Delta has no people, so its two districts do not count.
    ([0, 1, 1, 2,
      0, 1, 2, 2,
      0, 0, 2, 1],
     {("Alpha", 0): 2, ("Alpha", 1): 1, ("Beta", 0): 2, ("Gamma", 1): 1,
      ("Delta", 1): 0},
     1, 1),
    # Beta in three districts (one over its 2) and Gamma in two (one over).
    ([0, 0, 1, 2,
      0, 1, 1, 1,
      2, 0, 2, 2],
     {("Alpha", 0): 1, ("Alpha", 1): 1, ("Beta", 0): 3, ("Gamma", 1): 2,
      ("Delta", 1): 0},
     2, 2),
    # The same district on both sides of the line: Alpha is still two
    # pieces, each in one district, so no excess.
    ([0, 0, 0, 1,
      2, 2, 1, 1,
      0, 0, 1, 1],
     {("Alpha", 0): 1, ("Alpha", 1): 1, ("Beta", 0): 2, ("Gamma", 1): 1,
      ("Delta", 1): 0},
     0, 0),
])
def test_touches_min_d_and_excess_match_a_hand_count(grid, assignment,
                                                     touches, excess, split):
    _ids, names, data = grid
    sc = subunit_counts(np.array(assignment), data, K, POPS)
    for (sub, county), want in touches.items():
        assert sc.touches[_piece(data, names, sub, county)] == want, (sub, county)
    assert sc.excess == excess
    assert sc.split_pieces == split


def test_without_counties_a_sub_unit_is_one_piece():
    ids, names = parse_subunits(SUB_VALUES)
    data = build_subunit_data(ids, POPS, POPS.sum() / K, TOL,
                              subunit_names=names)
    assert data.n_pieces == 4
    # Alpha (30 people) spread over d0 and d1 is one piece touching two.
    sc = subunit_counts(np.array([0, 1, 1, 2, 0, 1, 2, 2, 0, 0, 2, 1]),
                        data, K, POPS)
    assert sc.touches[names.index("Alpha")] == 2


def test_score_term_is_ten_per_unit_with_its_own_weight(grid):
    _ids, _names, data = grid
    a = np.array([0, 0, 1, 2, 0, 1, 1, 1, 2, 0, 2, 2])   # excess 2
    cfg = ScoreConfig(weight_cut_edges=0.0, weight_wasserman_subunits=0.5)
    ps = score_plan(np.empty(0, dtype=np.int32), cfg, assignment=a,
                    populations=POPS, n_districts=K, subunit_data=data)
    assert ps.subunit_excess == 2 and ps.subunit_split_pieces == 2
    assert ps.wasserman_subunit_score == pytest.approx(20.0)
    assert ps.total == pytest.approx(10.0)
    # Its own term in the breakdown, apart from the rule 4 term.
    terms = {t.key: t for t in plan_terms(ps, cfg)}
    assert set(terms) == {"wasserman_subunits"}
    assert terms["wasserman_subunits"].label == "Wasserman: Sub-unit Splits"
    assert TERM_KEYS[-1] == "wasserman_subunits"


# ── Incremental ─────────────────────────────────────────────────────────────

def _random_map(seed: int, n: int = 600, k: int = 7):
    rng = np.random.default_rng(seed)
    county = rng.integers(0, 6, n)
    sub = rng.integers(-1, 40, n)               # -1 = none
    pops = rng.integers(0, 120, n)
    pops[rng.random(n) < 0.05] = 0
    ideal = pops.sum() / k
    data = build_subunit_data(sub, pops, ideal, 0.01, county_ids=county)
    return rng, county, sub, pops, data


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_incremental_matches_a_full_recompute_after_random_moves(seed):
    k = 7
    rng, _county, _sub, pops, data = _random_map(seed, k=k)
    n = len(pops)
    a = rng.integers(0, k, n).astype(np.int32)
    cache = SubunitCache(a, data, k, pops)
    full = subunit_counts(a, data, k, pops)
    assert (cache.current.excess, cache.current.split_pieces) == (
        full.excess, full.split_pieces)
    for step in range(400):
        new = a.copy()
        moved = rng.choice(n, size=int(rng.integers(1, 40)), replace=False)
        new[moved] = rng.integers(0, k, len(moved))
        snap = cache.propose(new)
        want = subunit_counts(new, data, k, pops)
        assert (snap.excess, snap.split_pieces) == (want.excess,
                                                    want.split_pieces), step
        if rng.random() < 0.5:
            cache.accept(snap)
            a = new
        # A rejected proposal leaves the accepted plan's counts alone.
        assert np.array_equal(cache.touches, subunit_counts(
            a, data, k, pops).touches)
    np.testing.assert_allclose(cache.matrix,
                               piece_district_matrix(a, data, k, pops))


def test_a_stale_snapshot_cannot_be_accepted():
    rng, _c, _s, pops, data = _random_map(5)
    a = rng.integers(0, 7, len(pops)).astype(np.int32)
    cache = SubunitCache(a, data, 7, pops)
    first = cache.propose(a.copy())
    second = cache.propose(a.copy())
    cache.accept(second)
    with pytest.raises(ValueError):
        cache.accept(first)


# ── Compliance ──────────────────────────────────────────────────────────────

def _evaluator(allowed: int = 0):
    ids, names = parse_subunits(SUB_VALUES)
    return ComplianceEvaluator(
        WASSERMAN, POPS, K, TOL, county_ids=COUNTY,
        county_names=["Adams", "Baker"], subunit_ids=ids,
        subunit_names=names, rule5_allowed=allowed)


def test_compliance_row_names_the_pieces_with_the_most_excess():
    ev = _evaluator()
    rep = ev.evaluate(np.array([0, 1, 1, 2, 0, 1, 2, 2, 0, 0, 2, 1]))
    check = {c.key: c for c in rep.checks}["subunits"]
    assert not check.passed
    assert rep.subunit_excess == 1 and rep.subunit_splits == 1
    # Alpha crosses the county line, so its piece is named with the county.
    assert rep.subunit_worst == (("Alpha (Adams)", 1, 2, 1),)
    assert check.value == "1 split piece(s), excess 1 (allowed 0)"
    assert check.detail.startswith("Alpha (Adams) +1")
    clean = ev.evaluate(np.array([0, 0, 0, 1, 2, 2, 1, 1, 0, 0, 1, 1]))
    assert {c.key: c for c in clean.checks}["subunits"].passed


def test_at_most_five_pieces_are_named():
    rng, county, sub, pops, _data = _random_map(3)
    ids, names = parse_subunits([str(s) if s >= 0 else "none" for s in sub])
    ev = ComplianceEvaluator(WASSERMAN, pops, 7, 0.01, county_ids=county,
                             subunit_ids=ids, subunit_names=names)
    rep = ev.evaluate(rng.integers(0, 7, len(pops)))
    assert rep.subunit_excess > 5
    assert len(rep.subunit_worst) == 5
    excesses = [e for _n, e, _t, _m in rep.subunit_worst]
    assert excesses == sorted(excesses, reverse=True)


def test_the_best_compliant_tracker_uses_the_threshold():
    plan = np.array([0, 1, 1, 2, 0, 1, 2, 2, 0, 0, 2, 1])   # excess 1
    strict, lenient = _evaluator(0), _evaluator(1)
    for ev, kept in ((strict, False), (lenient, True)):
        rep = ev.evaluate(plan)
        rule5 = {c.key: c for c in rep.checks}["subunits"]
        assert rule5.passed is kept
        # Only rule 5 is in question here (this plan's populations are far
        # off), so the tracker sees rule 5 alone.
        tracker = BestCompliantTracker("score")
        assert tracker.offer(plan, replace(rep, checks=(rule5,)), 1.0) is kept


def test_rule_set_run_carries_the_threshold_and_bias():
    rs = RuleSetRun(WASSERMAN, 0.001, subunit_bias=3.0, rule5_allowed=2)
    assert rs.subunit_bias == 3.0 and rs.rule5_allowed == 2
    assert RuleSetRun(WASSERMAN, 0.001).rule5_allowed == 0


# ── Geography test and guided settings ──────────────────────────────────────

def test_geography_test_counts_sub_units_and_pieces(grid):
    ids, names, _data = grid
    # Grid edges: right and down neighbours.
    eu, ev = [], []
    for r in range(3):
        for c in range(4):
            i = 4 * r + c
            if c < 3:
                eu.append(i)
                ev.append(i + 1)
            if r < 2:
                eu.append(i)
                ev.append(i + 4)
    eu, ev = np.array(eu), np.array(ev)
    test = geography_test(POPS, COUNTY, K, TOL, edge_u=eu, edge_v=ev,
                          county_names=["Adams", "Baker"],
                          subunit_ids=ids, subunit_names=names)
    assert (test.n_subunits, test.n_pieces) == (4, 5)
    assert [(p.name, p.min_d) for p in test.big_pieces] == [("Beta", 2)]
    sub = ids
    crossing = sum(1 for u, v in zip(eu, ev) if sub[u] != sub[v])
    assert test.subunit_cross_share == pytest.approx(crossing / len(eu))
    assert "Rule 5" in test.feasibility
    # Round trip through the cache's JSON.
    back = GeographyTest.from_json(test.to_json())
    assert back.big_pieces == test.big_pieces
    assert back.n_pieces == 5
    # A test cached before rule 5 existed still reads.
    old = GeographyTest.from_json(test.to_json().replace('"big_pieces"',
                                                         '"_gone"')
                                  .replace(',"_gone":[{"name":"Beta","pop":60.0,'
                                           '"ratio":1.5,"min_d":2}]', ''))
    assert old.big_pieces == ()


def test_geography_test_without_sub_units_is_unchanged(grid):
    eu = np.array([0, 1, 2])
    ev = np.array([1, 2, 3])
    test = geography_test(POPS, COUNTY, K, TOL, edge_u=eu, edge_v=ev)
    assert (test.n_subunits, test.n_pieces, test.big_pieces) == (0, 0, ())
    assert "Rule 5" not in test.feasibility


def test_guided_rule_5_weight_is_a_third_of_the_county_weight():
    assert GU.RULE5_SHARE == pytest.approx(1 / 3)
    assert GU.subunit_weight(6) == 2.0
    assert GU.subunit_weight(1) == 0.33
    assert GU.subunit_weight(0) == 0.0
    probe = ProbeSummary(n=4, d_perimeter=(1.0, -2.0, 0.5, 3.0),
                         d_violations=(0.0, 1.0, 0.0, -1.0),
                         d_subunits=(1.0, 0.0, -1.0, 0.0))
    base = dict(rule_set=WASSERMAN, num_districts=3, tolerance=0.001,
                total_pop=120.0, ideal=40.0, people_tol=0, low=40, high=40,
                n_units=12, unit_median=10.0, unit_p90=15.0, band_width=0,
                granularity_warning=False, cross_share=0.5, probe=probe)
    with_sub = GeographyTest(**base, n_subunits=4, n_pieces=5,
                             subunit_cross_share=0.25)
    without = GeographyTest(**base)
    g = GU.suggest_wasserman(with_sub, popdev_reference=60.0)
    assert g.has_subunits
    assert g.weight_subunits == GU.subunit_weight(g.weight_wasserman)
    assert g.rule5_allowed == 0
    # clamp(2 / 0.25, 2, 10) = 8, kept at or below the county bias (4).
    assert g.county_bias == 4
    assert g.subunit_bias == 4
    g0 = GU.suggest_wasserman(without, popdev_reference=60.0)
    assert not g0.has_subunits and g0.weight_subunits == 0.0
    # The temperature follows the rule 5 weight too.
    assert g.initial_temp != g0.initial_temp or not any(probe.d_subunits)


def test_sub_unit_bias_stays_at_or_below_the_county_bias():
    assert GU.subunit_bias(0.4, 10) == 5          # clamp(2 / 0.4) = 5
    assert GU.subunit_bias(0.05, 6) == 6          # 10, held to the county's 6
    assert GU.subunit_bias(0.0, 3) == 3


# ── Moves ───────────────────────────────────────────────────────────────────

def test_sub_unit_bias_leaves_moves_unchanged_when_off():
    """With no Sub-unit-edge bias the tree draws exactly what it drew
    before: the same seed gives the same cut."""
    from mosaic.recom.tree import FbcScratch, find_balanced_cut_fast

    rng = np.random.default_rng(0)
    side = 12
    n = side * side
    eu, ev = [], []
    for r in range(side):
        for c in range(side):
            i = side * r + c
            if c < side - 1:
                eu.append(i)
                ev.append(i + 1)
            if r < side - 1:
                eu.append(i)
                ev.append(i + side)
    eu = np.array(eu, dtype=np.int32)
    ev = np.array(ev, dtype=np.int32)
    pops = rng.integers(50, 150, n).astype(np.float64)
    county = (np.arange(n) % side >= side // 2).astype(np.int32)
    sub = (np.arange(n) // 20).astype(np.int32)
    nodes = np.arange(n, dtype=np.int32)

    def cut(**kw):
        np.random.seed(11)
        m = len(eu)
        scratch = FbcScratch(np.zeros(n, dtype=np.bool_),
                             np.zeros(n, dtype=np.int32),
                             np.zeros(m, dtype=np.int32),
                             np.zeros(m, dtype=np.int32))
        return find_balanced_cut_fast(eu, ev, scratch, nodes, pops,
                                      pops.sum() / 2, 0.05,
                                      county_array=county, county_bias=4.0,
                                      **kw)

    assert cut() == cut(subunit_array=sub, subunit_bias=1.0)
    assert cut(subunit_array=sub, subunit_bias=5.0) is not None


# ── No sub-unit column: nothing changes ─────────────────────────────────────

@pytest.fixture(scope="module")
def nc_runner():
    pytest.importorskip("geopandas")
    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    state = SharedState()
    algo = AlgorithmRunner(state)
    inspection = inspect_shapefile(str(SHAPEFILE))
    config = ShapefileConfig(
        pop_col=inspection.hint_pop_col, id_col=inspection.hint_id_col,
        county_col=inspection.hint_county_col, elections=[], demographics={})
    assert algo.complete_load(inspection, config), state.error_message
    return algo, inspection, config


def test_no_sub_unit_column_leaves_scoring_unchanged(nc_runner):
    from mosaic.recom.partition import create_initial_partition

    runner, _insp, _cfg = nc_runner
    assert runner.subunit_array is None
    k = 14
    a = create_initial_partition(runner.graph, runner.populations, k, 0.02,
                                 seed=4)
    cuts = runner.graph_ctx.compute_cut_edges(a)
    base = ScoreConfig(weight_cut_edges=1.0, weight_wasserman_splits=2.0,
                       weight_wasserman_shortfall=2.0,
                       weight_total_perimeter=1.0)
    skw = runner.score_kwargs(k, 0.02, base)
    assert skw["subunit_data"] is None
    before = score_plan(cuts, base, assignment=a, **skw)
    # A rule 5 weight with no sub-unit data adds nothing.
    with_w = ScoreConfig(**{**vars(base), "weight_wasserman_subunits": 0.67})
    skw2 = runner.score_kwargs(k, 0.02, with_w)
    assert skw2["subunit_data"] is None
    after = score_plan(cuts, with_w, assignment=a, **skw2)
    assert after.total == before.total
    assert after.subunit_excess == 0 and after.wasserman_subunit_score == 0.0
    # The run's proposal caches add nothing either.
    runner.state.update(num_districts=k, pop_tolerance=0.02, rule_set=None)
    skw3, cache = runner._prepare_scoring(base, a)
    assert "_subunit_counts" not in skw3
    assert cache is None or cache.subunits is None


def test_no_sub_unit_column_leaves_the_compliance_checks_unchanged(nc_runner):
    runner, _insp, _cfg = nc_runner
    rs = RuleSetRun(WASSERMAN, 0.001)
    ev = runner.compliance_evaluator(rs, 14)
    rep = ev.evaluate(np.zeros(len(runner.populations), dtype=np.int32))
    assert [c.key for c in rep.checks] == ["units", "population", "whole",
                                           "splits"]
    assert rep.subunit_excess is None


def test_a_sub_unit_column_loads_like_the_county_column(nc_runner, tmp_path):
    """A copy of the sample with a PLACE column (a precinct-group code, with
    every fourth group "none") and a name column."""
    import geopandas as gpd

    from mosaic.io.inspect import inspect_shapefile

    _runner, _insp, config = nc_runner
    gdf = gpd.read_file(SHAPEFILE)
    group = gdf["GEOID20"].str[:8]
    codes, inv = np.unique(group, return_inverse=True)
    place = np.where(inv % 4 == 0, "none", group)
    gdf["PLACE"] = place
    gdf["place_nm"] = ["Town " + p if p != "none" else "" for p in place]
    path = tmp_path / "nc_places.shp"
    gdf.to_file(path)

    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.validate import check_subunit_column

    insp = inspect_shapefile(str(path))
    assert check_subunit_column(insp, "PLACE") == ""
    assert check_subunit_column(insp, "POP") == ""          # integers pass
    cfg = type(config)(**{**vars(config), "subunit_col": "PLACE",
                          "subunit_name_col": "place_nm"})
    algo = AlgorithmRunner(SharedState())
    assert algo.complete_load(insp, cfg)
    assert algo.subunit_array is not None
    assert np.array_equal(algo.subunit_none, place == "none")
    assert (algo.subunit_array[place == "none"] == -1).all()
    assert all(n.startswith("Town ") for n in algo.subunit_names)

    # The run's cache follows a full recompute through real moves.
    from mosaic.recom.partition import create_initial_partition
    from mosaic.recom.recombination import recom_step_ig

    k = 14
    a = create_initial_partition(algo.graph, algo.populations, k, 0.05, seed=2)
    cfg_s = ScoreConfig(weight_cut_edges=0.0, weight_wasserman_subunits=1.0)
    algo.state.update(num_districts=k, pop_tolerance=0.05,
                      rule_set=RuleSetRun(WASSERMAN, 0.05, subunit_bias=3.0))
    skw, cache = algo._prepare_scoring(cfg_s, a)
    assert cache is not None and cache.subunits is not None
    data = skw["subunit_data"]
    ideal = algo.populations.sum() / k
    np.random.seed(7)
    cuts = algo.graph_ctx.compute_cut_edges(a)
    for _ in range(60):
        new, ok, new_cuts = recom_step_ig(
            algo.graph_ctx, a, algo.populations, ideal, 0.05, cuts,
            county_array=algo.county_array, county_bias=2.0,
            subunit_array=algo.subunit_array, subunit_bias=3.0)
        if not ok:
            continue
        cache.propose(new, skw)
        ps = score_plan(new_cuts, cfg_s, assignment=new, **skw)
        want = subunit_counts(new, data, k, algo.populations)
        assert ps.subunit_excess == want.excess
        cache.accept()
        a, cuts = new, new_cuts

    # Compliance names pieces by place_nm.
    ev = algo.compliance_evaluator(RuleSetRun(WASSERMAN, 0.05), k)
    rep = ev.evaluate(a)
    assert rep.subunit_excess == subunit_counts(
        a, build_subunit_data(algo.subunit_array, algo.populations, ideal,
                              0.05, county_ids=algo.county_array),
        k, algo.populations).excess
    assert all(name.startswith("Town ") for name, *_r in rep.subunit_worst)


def test_open_recent_remembers_the_sub_unit_columns():
    from mosaic.gui.app.menu_mixin import MenuMixin
    from mosaic.io.inspect import ShapefileConfig

    plain = ShapefileConfig(pop_col="POP", id_col="GEOID20", county_col="CTY")
    js = MenuMixin._shapefile_config_json(plain)
    # An entry without sub-units reads exactly as it did before.
    assert "subunit_col" not in js and "subunit_name_col" not in js
    back = MenuMixin._shapefile_config_from_json(js)
    assert back.subunit_col is None and back.subunit_name_col is None

    with_sub = ShapefileConfig(pop_col="POP", id_col="GEOID20",
                               county_col="CTY", subunit_col="PLACE",
                               subunit_name_col="place_nm")
    js = MenuMixin._shapefile_config_json(with_sub)
    assert js["subunit_col"] == "PLACE" and js["subunit_name_col"] == "place_nm"
    back = MenuMixin._shapefile_config_from_json(js)
    assert (back.subunit_col, back.subunit_name_col) == ("PLACE", "place_nm")


def test_presets_carry_the_rule_5_weight_and_settings(tmp_path):
    from mosaic.presets import default_preset, read_preset, to_score_config, write_preset

    p = default_preset()
    assert p["wasserman_rules"]["weight_subunits"] == pytest.approx(0.33)
    assert p["rule_set"]["rule5_allowed"] == 0
    assert p["rule_set"]["subunit_bias"] == 1
    p["wasserman_rules"].update(enabled=True, weight_subunits=1.5)
    p["rule_set"].update(rule5_allowed=3, subunit_bias=4)
    path = tmp_path / "r5.toml"
    write_preset(path, p)
    back, _warnings = read_preset(path)
    assert back["wasserman_rules"]["weight_subunits"] == pytest.approx(1.5)
    assert (back["rule_set"]["rule5_allowed"], back["rule_set"]["subunit_bias"]) == (3, 4)
    assert to_score_config(back).weight_wasserman_subunits == pytest.approx(1.5)
