"""Rule sets: the geography test, the carve-first builder, the compliance
check and the best-compliant tracker, without a window.

The map tests run on the bundled North Carolina sample at k = 14 and the
Least perimeter (Wasserman) tolerance of 0.1%. The rest run on hand-made
graphs whose answers can be worked out on paper.
"""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from mosaic.recom.partition import (
    create_compliant_partition,
    required_whole_districts,
)
from mosaic.rules import HOUSE, RULE_SETS, WASSERMAN, RuleSetRun
from mosaic.rules import guided as GU
from mosaic.rules.compliance import (
    BestCompliantTracker,
    ComplianceEvaluator,
    ComplianceReport,
    RuleCheck,
)
from mosaic.rules.geography import (
    GeographyTest,
    ProbeSummary,
    county_graph,
    feasibility_line,
    geography_test,
    link_counties,
    people_tolerance,
    split_lower_bound,
)
from mosaic.scoring.county_splits import wasserman_counts

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"
K = 14
TOL = 0.001


# ── Fixtures ─────────────────────────────────────────────────────────────────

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
        county_col=inspection.hint_county_col, elections=[], demographics={})
    assert algo.complete_load(inspection, config), state.error_message
    assert algo.county_array is not None
    return algo


@pytest.fixture(scope="module")
def nc_test(runner):
    ctx = runner.graph_ctx
    return geography_test(
        runner.populations, runner.county_array, K, TOL,
        edge_u=ctx.edge_u, edge_v=ctx.edge_v,
        real_edge_mask=ctx.real_edge_mask, county_names=runner.county_names,
        rule_set=WASSERMAN)


@pytest.fixture(scope="module")
def nc_compliant(runner):
    """The carve-first starting plan at k = 14, 0.1%."""
    built = create_compliant_partition(
        runner.graph, runner.populations, K, TOL, runner.county_array, seed=3)
    assert built is not None
    return built


def _evaluator(runner, rule_set=WASSERMAN, tolerance=TOL, k=K, **kw):
    ctx = runner.graph_ctx
    return ComplianceEvaluator(
        rule_set, runner.populations, k, tolerance,
        county_ids=runner.county_array, county_names=runner.county_names,
        perimeter_data=runner.perimeter_data, edge_u=ctx.edge_u,
        edge_v=ctx.edge_v, **kw)


# ── 1. The geography test against a hand calculation (NC, k = 14) ───────────

def test_geography_numbers_match_a_hand_calculation(runner, nc_test):
    pops = np.asarray(runner.populations, dtype=np.float64)
    cid = np.asarray(runner.county_array, dtype=np.int64)
    total = pops.sum()
    ideal = total / K

    # Ideal, people tolerance and the allowed range.
    assert nc_test.ideal == pytest.approx(ideal)
    assert nc_test.people_tol == math.floor(ideal * TOL)
    assert nc_test.low == math.ceil(ideal - nc_test.people_tol)
    assert nc_test.high == math.floor(ideal + nc_test.people_tol)
    assert nc_test.band_width == 2 * nc_test.people_tol

    # Required whole districts: floor(P_c / I), county by county.
    cpops = np.zeros(cid.max() + 1)
    for c, p in zip(cid, pops):
        cpops[c] += p
    required = {c: int(cpops[c] // ideal) for c in range(len(cpops)) if cpops[c] > 0}
    rows = {r.county: r for r in nc_test.counties}
    assert set(rows) == set(required)
    for c, need in required.items():
        assert rows[c].required == need, rows[c].name
        assert rows[c].pop == pytest.approx(cpops[c])
        assert rows[c].ratio == pytest.approx(cpops[c] / ideal)
        assert rows[c].leftover == pytest.approx(cpops[c] - need * ideal)
    assert nc_test.total_required == sum(required.values())
    assert nc_test.counties_required == sum(1 for v in required.values() if v >= 1)

    # The split cap is k - 1.
    assert nc_test.split_cap == K - 1

    # The population-only lower bound: each county touches at least
    # ceil(P_c / (I + floor(I t))) districts.
    cap = ideal + nc_test.people_tol
    bound = sum(math.ceil(p / cap) - 1 for p in cpops if p > 0)
    assert nc_test.split_lower_bound == bound

    # Sorted by population, largest first.
    assert [r.pop for r in nc_test.counties] == sorted(
        (r.pop for r in nc_test.counties), reverse=True)


def test_geography_numbers_on_the_nc_sample(nc_test):
    """The numbers the dialog shows for NC at k = 14, 0.1%, written out."""
    assert nc_test.n_units == 2666
    assert nc_test.people_tol == 745
    assert (nc_test.low, nc_test.high) == (744926, 746415)
    assert nc_test.total_required == 2
    assert nc_test.counties_required == 2
    assert nc_test.split_cap == 13
    assert nc_test.split_lower_bound == 2
    assert [r.name for r in nc_test.counties if r.required] == ["183", "119"]
    # The median unit is wider than the 1,490-person band: the warning fires.
    assert nc_test.unit_median > nc_test.band_width
    assert nc_test.granularity_warning
    assert nc_test.feasibility.startswith(
        "Rule 3 needs 2 whole districts in 2 counties")


def test_link_counties_are_articulation_points():
    # Counties 0 - 1 - 2 in a row, 3 hanging off 1: 1 is the only link.
    edge_u = np.array([0, 1, 1])
    edge_v = np.array([1, 2, 3])
    g = county_graph(edge_u, edge_v, np.arange(4), 4)
    assert link_counties(g) == {1}


def test_people_tolerance_and_split_bound_by_hand():
    assert people_tolerance(745_671.4, 0.001) == 745
    # Two counties of 2.5 and 1.0 districts at I = 100, t = 0: 3 + 1 touches.
    assert split_lower_bound([250.0, 100.0], 100.0, 0) == 2
    # An empty county adds nothing.
    assert split_lower_bound([0.0, 100.0], 100.0, 0) == 0


def test_short_leftover_flag():
    """A county with a whole district whose leftover, even with its only
    neighbour's, is short of another district."""
    # Ideal 100 (k = 3, 300 people): county 0 has 130 (1 whole, leftover 30),
    # county 1 has 40 (leftover 40) and is county 0's only neighbour; county
    # 2 has 130, next to county 1 only.
    pops = np.array([65, 65, 40, 65, 65], dtype=np.float64)
    cid = np.array([0, 0, 1, 2, 2])
    edge_u = np.array([0, 1, 2, 3])
    edge_v = np.array([1, 2, 3, 4])
    test = geography_test(pops, cid, 3, 0.01, edge_u=edge_u, edge_v=edge_v)
    rows = {r.county: r for r in test.counties}
    assert rows[0].required == 1 and rows[0].leftover == pytest.approx(30)
    assert rows[0].short            # 30 + 40 < 99
    assert not rows[1].short        # nothing required there
    assert rows[1].link             # the only way from county 0 to county 2


def test_geography_test_round_trips_through_json(nc_test):
    probe = ProbeSummary(n=3, attempts=4, start="plan",
                         d_perimeter=(1.0, -2.0, 0.5), d_violations=(0, 1, -1),
                         moves={"recom2": 2, "recom3": 0, "flip": 1})
    test = nc_test.with_probe(probe)
    back = GeographyTest.from_json(test.to_json())
    assert back == test
    assert back.probe.perimeter_median == pytest.approx(1.0)
    assert back.feasibility == feasibility_line(test)


# ── 2. The carve-first builder ──────────────────────────────────────────────

def _check_compliant_plan(graph, pops, cid, k, tol, built):
    a = np.asarray(built.assignment)
    assert a.min() == 0 and a.max() == k - 1 and (a >= 0).all()
    pops = np.asarray(pops, dtype=np.float64)
    ideal = pops.sum() / k
    dp = np.bincount(a, weights=pops, minlength=k)
    assert np.all(np.abs(dp - ideal) <= tol * ideal + 1e-6)
    for d in range(k):
        assert nx.is_connected(graph.subgraph(np.flatnonzero(a == d).tolist()))
    # Every carved district lies wholly in the county it was carved for.
    for d, c in built.carved:
        assert set(np.asarray(cid)[a == d].tolist()) == {c}
    assert not built.skipped
    required = required_whole_districts(pops, cid, k)
    _t, cap, _excess, shortfall, _w = wasserman_counts(
        a, np.asarray(cid), pops, ideal, k, required=required)
    assert cap == k - 1
    return shortfall


def test_carve_first_has_no_shortfall_on_the_nc_sample(runner, nc_compliant):
    shortfall = _check_compliant_plan(
        runner.graph, runner.populations, runner.county_array, K, TOL,
        nc_compliant)
    assert shortfall == 0
    # Both required districts were carved, one per county.
    # Each required district was carved inside its county.
    names = runner.county_names
    carved = [names[c] for _d, c in nc_compliant.carved]
    assert carved.count("183") >= 1 and carved.count("119") >= 1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_carve_first_on_a_grid_with_two_big_counties(seed):
    # A 12 x 12 grid of 10-person units, k = 6 (ideal 240). County 0 is the
    # left 6 x 7 block (420 people, one whole district), county 1 the right
    # 6 x 10 block (600 people, two). Every other unit is in small counties
    # of 2 x 2 units.
    n = 12
    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(n, n),
                                           ordering="sorted")
    pops = np.full(n * n, 10.0)
    cid = np.empty(n * n, dtype=np.int64)
    small = {}
    for i in range(n):
        for j in range(n):
            u = i * n + j
            if i < 6 and j < 7:
                cid[u] = 0
            elif i >= 6 and j >= 2:
                cid[u] = 1
            else:
                cid[u] = small.setdefault((i // 2, j // 2), 2 + len(small))
    # Number the small counties densely after the two big ones.
    _u, cid = np.unique(cid, return_inverse=True)
    k, tol = 6, 0.05
    required = required_whole_districts(pops, cid, k)
    assert required[0] == 1 and required[1] == 2
    assert required.sum() == 3

    built = create_compliant_partition(g, pops, k, tol, cid, seed=seed)
    assert built is not None
    assert _check_compliant_plan(g, pops, cid, k, tol, built) == 0
    carved = [c for _d, c in built.carved]
    assert carved.count(0) >= 1 and carved.count(1) >= 2


# ── 3. The compliance view against an independent recompute ───────────────

def _independent(a, pops, cid, k, tol, data, geoms=None):
    """Every number the card shows, computed the long way."""
    ideal = pops.sum() / k
    dp = np.zeros(k)
    for u, d in enumerate(a):
        dp[d] += pops[u]
    max_dev = max(abs(x - ideal) for x in dp) / ideal
    n_c = int(cid.max()) + 1
    touches = [set() for _ in range(n_c)]
    members = [set() for _ in range(k)]
    for u, d in enumerate(a):
        members[d].add(int(cid[u]))
        if pops[u] > 0:
            touches[cid[u]].add(int(d))
    splits = sum(max(0, len(t) - 1) for t in touches)
    cpops = np.zeros(n_c)
    for u in range(len(a)):
        cpops[cid[u]] += pops[u]
    whole = np.zeros(n_c, dtype=int)
    for d in range(k):
        if len(members[d]) == 1:
            whole[next(iter(members[d]))] += 1
    required = np.floor(cpops / ideal).astype(int)
    shortfall = int(np.maximum(required - whole, 0).sum())
    perimeter = None
    if geoms is not None:
        from shapely import union_all
        perimeter = sum(union_all(geoms[a == d]).length for d in range(k))
    return {"max_dev": max_dev, "pop_ok": max_dev <= tol + 1e-9,
            "splits": splits, "shortfall": shortfall,
            "short": {c for c in range(n_c) if required[c] > whole[c]},
            "perimeter": perimeter}


def test_compliance_matches_an_independent_recompute(runner, nc_compliant):
    """The carved plan, then random flips and ReCom moves from it at 0.5%:
    the card's numbers on every tenth plan against the long way round, and
    the perimeter against shapely every so often."""
    from mosaic.recom.flip import flip_step_ig
    from mosaic.recom.recombination import recom_step_ig

    ctx = runner.graph_ctx
    pops = np.asarray(runner.populations, dtype=np.float64)
    cid = np.asarray(runner.county_array, dtype=np.int64)
    geoms = runner.gdf.geometry.to_numpy()
    tol = 0.005           # the moves' limit
    rule = 0.002          # rule 2's: the carved start passes it, moves break it
    ev = _evaluator(runner, tolerance=rule)
    ideal = pops.sum() / K
    seen = {"population": set(), "whole": set()}

    def check(a, step, with_shape):
        want = _independent(a, pops, cid, K, rule, runner.perimeter_data,
                            geoms if with_shape else None)
        rep = ev.evaluate(a, step)
        by_key = {c.key: c for c in rep.checks}
        assert [c.key for c in rep.checks] == ["units", "population", "whole",
                                               "splits"]
        assert rep.iteration == step
        assert rep.max_deviation == pytest.approx(want["max_dev"], abs=1e-12)
        assert by_key["population"].passed == want["pop_ok"]
        assert rep.total_splits == want["splits"]
        assert rep.split_cap == K - 1
        assert by_key["splits"].passed == (want["splits"] <= K - 1)
        assert rep.shortfall == want["shortfall"]
        assert by_key["whole"].passed == (want["shortfall"] == 0)
        named = {runner.county_names[c] for c in want["short"]}
        assert {s.split(" (")[0] for s in rep.short_counties} == named
        assert by_key["units"].passed
        assert rep.all_pass == all(c.passed for c in rep.checks)
        if with_shape:
            assert rep.perimeter == pytest.approx(want["perimeter"], rel=1e-9)
        for key in seen:
            seen[key].add(by_key[key].passed)

    a = np.asarray(nc_compliant.assignment, dtype=np.int32).copy()
    check(a, 0, True)
    np.random.seed(5)
    cuts = ctx.compute_cut_edges(a)
    checked = shapes = 0
    for step in range(1, 601):
        step_fn = recom_step_ig if step % 4 == 0 else flip_step_ig
        new, valid, new_cuts = step_fn(ctx, a, runner.populations, ideal, tol,
                                       cuts)
        if not valid:
            continue
        a, cuts = new, new_cuts
        if step % 10:
            continue
        with_shape = step % 100 == 0
        check(a, step, with_shape)
        checked += 1
        shapes += with_shape
    assert checked >= 40 and shapes >= 3
    # Both outcomes of rule 2 were checked; rule 3 held at the start.
    assert seen["population"] == {True, False}
    assert True in seen["whole"]


def test_compliance_on_the_hand_made_plans():
    # The Wasserman score's own 7-precinct example (tests/test_wasserman.py):
    # counties 0 (400 people) and 1 (200), k = 3, ideal 200.
    cid = np.array([0, 0, 0, 0, 1, 1, 1])
    pops = np.array([100, 100, 100, 100, 100, 100, 0], dtype=np.float64)
    ev = ComplianceEvaluator(WASSERMAN, pops, 3, 0.001, county_ids=cid,
                             county_names=["Ash", "Birch"])
    a = ev.evaluate(np.array([0, 0, 1, 2, 1, 2, 2]))
    assert (a.total_splits, a.split_cap, a.shortfall) == (3, 2, 2)
    assert set(a.failing) == {"splits", "whole"}
    assert a.short_counties == ("Ash (1)", "Birch (1)")
    b = ev.evaluate(np.array([0, 0, 1, 1, 2, 2, 2]))
    assert b.all_pass and (b.total_splits, b.shortfall) == (1, 0)
    # The empty precinct in d0 leaves Birch's district whole in population
    # terms but not entirely inside the county.
    c = ev.evaluate(np.array([0, 0, 1, 1, 2, 2, 0]))
    assert c.failing == ["whole"] and c.short_counties == ("Ash (1)",)


def test_subunit_rule_counts_splits_beyond_what_size_needs():
    cid = np.zeros(6, dtype=int)
    pops = np.full(6, 10.0)
    # Sub-unit 0 = units 0-1 (fits one district), 1 = units 2-5 (40 people:
    # larger than one district of 30, so it needs two and two are no excess).
    # Rule 5 counted per piece; see tests/test_subunit_rule.py.
    sub = np.array([0, 0, 1, 1, 1, 1])
    ev = ComplianceEvaluator(WASSERMAN, pops, 2, 0.01, county_ids=cid,
                             subunit_ids=sub, subunit_names=["Ward A", "Ward B"])
    ok = ev.evaluate(np.array([0, 0, 0, 1, 1, 1]))
    assert ok.subunit_splits == 0 and ok.subunit_excess == 0
    bad = ev.evaluate(np.array([0, 1, 0, 0, 1, 1]))
    assert bad.subunit_splits == 1 and bad.subunit_excess == 1
    assert {c.key: c for c in bad.checks}["subunits"].detail == (
        "Ward A +1 (2 districts, needs 1)")


def test_house_compliance_uses_the_county_rule(runner, nc_compliant):
    ev = _evaluator(runner, rule_set=HOUSE, tolerance=0.05)
    rep = ev.evaluate(nc_compliant.assignment)
    keys = [c.key for c in rep.checks]
    assert keys == ["units", "population", "county_rule"]
    assert rep.violations is not None
    assert {c.key: c for c in rep.checks}["county_rule"].passed == (rep.violations == 0)


# ── 4. The best compliant tracker ───────────────────────────────────────────

def _report(passes: dict, perimeter: float, iteration: int = 0) -> ComplianceReport:
    checks = tuple(RuleCheck(k, k, ok, "") for k, ok in passes.items())
    return ComplianceReport(rule_set=WASSERMAN, checks=checks,
                            max_deviation=0.0, perimeter=perimeter,
                            iteration=iteration)


def test_tracker_never_stores_a_failing_plan():
    rng = np.random.default_rng(0)
    tracker = BestCompliantTracker("perimeter")
    keys = ("units", "population", "whole", "splits", "subunits")
    best = None
    for it in range(3000):
        passes = {k: bool(rng.random() < 0.85) for k in keys}
        passes["units"] = True
        perimeter = float(rng.uniform(10, 100))
        plan = rng.integers(0, 5, 20)
        took = tracker.offer(plan, _report(passes, perimeter, it))
        ok = all(passes.values())
        if not ok:
            assert not took
        elif best is None or perimeter < best:
            assert took
            best = perimeter
        else:
            assert not took
        if tracker.report is not None:
            assert tracker.report.all_pass
            assert tracker.value == pytest.approx(best)
    assert tracker.assignment is not None


def test_tracker_ignores_a_failing_plan_even_when_it_is_shorter():
    tracker = BestCompliantTracker("perimeter")
    good = np.array([0, 1, 1])
    assert tracker.offer(good, _report({"units": True, "whole": True}, 50.0, 1))
    shorter = np.array([1, 1, 0])
    assert not tracker.offer(shorter, _report({"units": True, "whole": False}, 1.0, 2))
    np.testing.assert_array_equal(tracker.assignment, good)
    assert tracker.iteration == 1
    # The stored plan is a copy: changing the caller's array changes nothing.
    good[:] = 9
    assert tracker.assignment.tolist() == [0, 1, 1]


def test_tracker_by_score_and_rescore():
    tracker = BestCompliantTracker("score")
    rep = _report({"units": True}, None)
    assert tracker.offer(np.zeros(3), rep, score=12.0)
    assert not tracker.offer(np.ones(3), rep, score=12.5)
    assert tracker.offer(np.ones(3), rep, score=3.0)
    tracker.rescore(7.0)
    assert tracker.value == 7.0
    perimeter = BestCompliantTracker("perimeter")
    perimeter.offer(np.zeros(3), _report({"units": True}, 40.0))
    perimeter.rescore(1.0)          # a length does not move with the weights
    assert perimeter.value == 40.0


def _grid(n=12):
    """An n x n grid of 10-person units, numbered row by row, with eight
    counties of 6 x 3 units (rows 0-5 / 6-11, columns 0-2 / 3-5 / 6-8 /
    9-11)."""
    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(n, n),
                                           ordering="sorted")
    cid = np.array([(i // 6) * 4 + j // 3 for i in range(n) for j in range(n)])
    return g, np.full(n * n, 10, dtype=np.int64), cid


def test_tracker_on_real_moves_stores_only_passing_plans():
    """Flips and ReCom moves on the grid at k = 4, every plan offered the
    run's way. Two counties to a district passes every rule; the walk
    splits counties until rule 4 fails and mends them again, so it sees
    both. The tracker must hold the best passing plan, never a failing one."""
    import igraph as ig

    from mosaic.recom.flip import flip_step_ig
    from mosaic.recom.recombination import GraphContext, recom_step_ig

    g, pops, cid = _grid()
    k, tol = 4, 0.05
    ctx = GraphContext(ig.Graph(n=g.number_of_nodes(), edges=list(g.edges())))
    ev = ComplianceEvaluator(WASSERMAN, pops, k, tol, county_ids=cid)
    tracker = BestCompliantTracker("perimeter")   # no geometry: by score
    a = np.array([(i // 6) * 2 + j // 6 for i in range(12) for j in range(12)],
                 dtype=np.int32)
    ideal = float(pops.sum()) / k
    cuts = ctx.compute_cut_edges(a)
    np.random.seed(4)
    seen = set()
    best = None
    for it in range(2500):
        step = recom_step_ig if it % 5 == 0 else flip_step_ig
        new, valid, new_cuts = step(ctx, a, pops, ideal, tol, cuts)
        if not valid:
            continue
        a, cuts = new, new_cuts
        report = ev.evaluate(a, it)
        score = float(len(cuts))
        took = tracker.offer(a, report, score)
        seen.add(report.all_pass)
        if report.all_pass and (best is None or score < best):
            best = score
            assert took
        else:
            assert not took
        if tracker.assignment is not None:
            again = ev.evaluate(tracker.assignment)
            assert again.all_pass, again.failing
            assert tracker.value == best
    assert seen == {True, False}
    assert tracker.assignment is not None


# ── A run: the runner offers every accepted plan ────────────────────────────

@pytest.fixture(scope="module")
def grid_runner(tmp_path_factory):
    """The grid as a shapefile in metres (UTM), loaded the app's way."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    tmp = tmp_path_factory.mktemp("grid")
    n, size = 12, 1000.0
    rows = [{"GEOID": f"G{i:02d}{j:02d}", "POP": 10,
             "COUNTY": f"C{(i // 6) * 4 + j // 3}",
             "geometry": box(j * size, (n - 1 - i) * size,
                             (j + 1) * size, (n - i) * size)}
            for i in range(n) for j in range(n)]
    path = tmp / "grid.shp"
    gpd.GeoDataFrame(rows, crs="EPSG:32617").to_file(path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MOSAIC_DATA_DIR", str(tmp / "data"))
        state = SharedState()
        algo = AlgorithmRunner(state)
        inspection = inspect_shapefile(str(path))
        config = ShapefileConfig(pop_col="POP", id_col="GEOID",
                                 county_col="COUNTY", elections=[],
                                 demographics={})
        assert algo.complete_load(inspection, config), state.error_message
        yield algo


def test_a_run_keeps_the_best_compliant_plan(grid_runner):
    from shapely import union_all

    from mosaic.gui.state import AlgorithmStatus
    from mosaic.scoring.score import ScoreConfig

    algo = grid_runner
    state = algo.state
    assert algo.perimeter_data.units_to_km == pytest.approx(0.001)
    assert not algo.crs_warning
    rule_set = RuleSetRun(WASSERMAN, 0.05, compliant_start=True)
    state.reset_run()
    state.update(
        num_districts=4, pop_tolerance=0.05, max_iterations=400, seed=3,
        shapefile_path=str(algo.state.shapefile_path),
        score_config=ScoreConfig(weight_cut_edges=0.0,
                                 weight_total_perimeter=1.0,
                                 weight_wasserman_splits=5.0,
                                 weight_wasserman_shortfall=5.0),
        rule_set=rule_set, hot_start_assignment=None,
        hot_start_locked_districts=())
    algo.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message

    # The live report is the current plan's.
    ev = algo.compliance_evaluator(rule_set, 4)
    live = state.compliance
    assert live is not None and live.rule_set == WASSERMAN
    assert [c.key for c in live.checks] == ["units", "population", "whole",
                                            "splits"]

    # The best compliant plan passes every rule, and its value is its
    # total perimeter, in metres and in km.
    best = state.best_compliant_assignment
    assert best is not None
    again = ev.evaluate(best)
    assert again.all_pass, again.failing
    assert state.best_compliant_report.all_pass
    assert state.best_compliant_value == pytest.approx(again.perimeter)
    geoms = algo.gdf.geometry.to_numpy()
    metres = sum(union_all(geoms[best == d]).length for d in range(4))
    assert again.perimeter == pytest.approx(metres)
    assert again.perimeter_km == pytest.approx(metres / 1000.0)
    # Separate from the best-scoring plan, which need not pass.
    assert state.best_assignment is not None


# ── Guided settings ─────────────────────────────────────────────────────────

def test_wasserman_weight_makes_one_violation_dominate():
    # One violation unit is 10 penalty points; with a Total Perimeter weight
    # of 28 and a p95 move of 3.61, 5x needs ceil(5 * 28 * 3.61 / 10) = 51.
    assert GU.wasserman_weight(5.0, 28, 3.61) == 51
    assert GU.multiple_of(51, 28, 3.61) >= 5.0
    assert GU.multiple_of(50, 28, 3.61) < 5.0
    assert GU.wasserman_weight(0.0, 28, 3.61) == 0
    # Dominant on the Goals ladder is 5x; Off is none.
    assert GU.dominance(100) == pytest.approx(5.0)
    assert GU.dominance(0) == 0.0
    assert GU.dominance_strength(5.0) == pytest.approx(100)


@pytest.mark.parametrize("share, want", [(0.173, 10), (0.25, 8), (0.5, 4),
                                         (0.9, 2), (1.0, 2), (0.0, 10)])
def test_county_bias_from_the_cross_county_share(share, want):
    assert GU.county_bias(share) == want


def test_iterations_and_temperature():
    # 100 * sqrt(2666 * 14) = 19,319 -> 19,000.
    assert GU.iterations(2666, 14) == 19_000
    assert GU.iterations(10, 2) == GU.ITER_MIN
    assert GU.iterations(10**9, 500) == GU.ITER_MAX
    probe = ProbeSummary(n=4, attempts=4, d_perimeter=(1.0, -2.0, 3.0, 0.5),
                         d_violations=(0, 1, 0, -1))
    test = GeographyTest(
        rule_set=WASSERMAN, num_districts=2, tolerance=0.001, total_pop=1.0,
        ideal=0.5, people_tol=0, low=0, high=1, n_units=4, unit_median=0.0,
        unit_p90=0.0, band_width=0, granularity_warning=False, probe=probe)
    # |28 dp + 2 * 10 * 0.2 dv| = 28, 52, 84, 10 -> median 40.
    assert GU.initial_temperature(test, 28, 2, 0.2) == pytest.approx(40.0)
    assert GU.initial_temperature(None, 28, 2) == 1.0


def test_suggestion_on_the_nc_sample(nc_test):
    probe = ProbeSummary(n=4, attempts=4, d_perimeter=(1.0, -2.0, 3.0, 4.0),
                         d_violations=(0, 1, 0, -1))
    guide = GU.suggest_wasserman(nc_test.with_probe(probe), popdev_reference=60.0)
    assert guide.tolerance == 0.001
    assert guide.staged                      # the granularity warning fired
    assert guide.weight_tp == GU.tp_weight(GU.TP_STRENGTH)
    assert guide.multiple >= GU.DOMINANCE_AT_DOMINANT
    assert guide.county_bias == GU.county_bias(nc_test.cross_share)
    assert guide.iterations == GU.iterations(2666, 14)
    assert guide.weight_popdev > 0           # Light while the start is staged


# ── The run's side of a rule set ────────────────────────────────────────────

def test_ramp_share_goes_from_twenty_percent_to_full():
    run = RuleSetRun(WASSERMAN, 0.001, ramp=True, ramp_start_share=0.2,
                     ramp_end=0.4)
    assert run.ramp_iterations(1000) == 400
    assert run.ramp_share(0, 1000) == pytest.approx(0.2)
    shares = [run.ramp_share(i, 1000) for i in range(0, 401, 20)]
    assert all(b >= a - 1e-12 for a, b in zip(shares, shares[1:]))
    assert run.ramp_share(400, 1000) == 1.0
    assert run.ramp_share(999, 1000) == 1.0
    assert RuleSetRun(WASSERMAN, 0.001).ramp_share(0, 1000) == 1.0
    assert RuleSetRun(HOUSE, 0.05, ramp=True).ramp_iterations(1000) == 0


def test_staged_schedule_reaches_the_rule_by_seventy_percent():
    from mosaic.gui.runner import _RATCHET_RAMP_START, ratchet_ceiling

    reach = 0.70
    window = (min(_RATCHET_RAMP_START, 0.5 * reach), reach)
    assert ratchet_ceiling(0.0, 0.005, 0.001, *window) == 0.005
    assert ratchet_ceiling(0.70, 0.005, 0.001, *window) == pytest.approx(0.001)
    assert ratchet_ceiling(0.95, 0.005, 0.001, *window) == pytest.approx(0.001)
    mid = ratchet_ceiling(0.5 * (window[0] + reach), 0.005, 0.001, *window)
    assert 0.001 < mid < 0.005


def test_rule_set_catalogue():
    assert RULE_SETS[WASSERMAN].menu_label == "Least perimeter (Wasserman)..."
    assert RULE_SETS[HOUSE].menu_label == "Texas House county rule..."
    assert RULE_SETS[WASSERMAN].tolerance == 0.001
    assert RULE_SETS[WASSERMAN].preset_stem == "rules_wasserman"


# ── The probe ───────────────────────────────────────────────────────────────

def test_probe_accepts_nothing_and_restores_the_generator(runner, nc_compliant):
    from mosaic.rules.probe import run_probe, violation_counter

    pops = runner.populations
    plan = np.asarray(nc_compliant.assignment, dtype=np.int32)
    before = plan.copy()
    count = violation_counter(WASSERMAN, runner.county_array, pops, K,
                              float(pops.sum()) / K)
    np.random.seed(123)
    expected = np.random.random(3)
    np.random.seed(123)
    probe = run_probe(runner.graph_ctx, plan, pops, K, 0.005,
                      violations=count, perimeter_data=runner.perimeter_data,
                      county_ids=runner.county_array, n_samples=60)
    np.testing.assert_array_equal(np.random.random(3), expected)
    np.testing.assert_array_equal(plan, before)
    assert probe.n == 60
    assert sum(probe.moves.values()) == 60
    assert probe.perimeter_p95 >= probe.perimeter_median >= 0
    assert len(probe.d_violations) == 60
    # No move can take the count below zero.
    assert min(probe.d_violations) >= -count(before)
    assert max(probe.d_violations) > 0 or min(probe.d_violations) < 0


# ── Presets ─────────────────────────────────────────────────────────────────

def test_rule_set_section_round_trips(tmp_path):
    from mosaic.presets import default_preset, read_preset, write_preset

    p = default_preset()
    p["rule_set"].update(active=WASSERMAN, staged_start=True, iterations=19000,
                         initial_temp=103.587, geography='{"a": 1}')
    p["wasserman_rules"].update(enabled=True, weight_splits=51,
                                weight_shortfall=51)
    path = tmp_path / "rules_wasserman_map.toml"
    write_preset(path, p)
    back, warnings = read_preset(path)
    assert warnings == []
    assert back["rule_set"] == p["rule_set"]
    assert back["wasserman_rules"] == p["wasserman_rules"]


def test_an_unknown_rule_set_is_refused():
    from mosaic.presets import PRESET_MARKER, PRESET_VERSION, parse_preset

    with pytest.raises(ValueError, match="rule_set.active"):
        parse_preset({PRESET_MARKER: PRESET_VERSION,
                      "rule_set": {"active": "nonsense"}})


def test_the_old_wasserman_checkbox_moves_to_its_own_score():
    from mosaic.presets import PRESET_MARKER, PRESET_VERSION, parse_preset

    preset, warnings = parse_preset({
        PRESET_MARKER: PRESET_VERSION,
        "county_splits": {"enabled": True, "weight_excess": 4,
                          "weight_unified": 6, "wasserman": True}})
    # Rule 5's weight, new since, reads its default.
    assert preset["wasserman_rules"] == {"enabled": True, "weight_splits": 4,
                                         "weight_shortfall": 6,
                                         "weight_subunits": 0.33}
    assert preset["county_splits"]["enabled"] is False
    assert any("wasserman_rules" in w for w in warnings)
    # Off, the key is dropped and Classic Splitting stays as it was.
    preset, _w = parse_preset({
        PRESET_MARKER: PRESET_VERSION,
        "county_splits": {"enabled": True, "wasserman": False}})
    assert preset["county_splits"]["enabled"] is True
    assert preset["wasserman_rules"]["enabled"] is False
