"""Repair moves for the Texas House county rule (mosaic.recom.repair)."""

from __future__ import annotations

import igraph as ig
import numpy as np
import pytest

from mosaic import county_rule as CR
from mosaic import perf as PF
from mosaic.recom import repair as RP
from mosaic.recom.recombination import GraphContext

LEGAL = 0.05


def _grid(w, h):
    return ig.Graph.Lattice([w, h], circular=False)


def _check_plan(g, plan, pops, k, ideal, tol):
    """Every district present, contiguous and within tol of ideal."""
    assert sorted(set(plan.tolist())) == list(range(k))
    for d in range(k):
        nodes = np.flatnonzero(plan == d)
        assert g.induced_subgraph(nodes.tolist()).is_connected(), d
        assert abs(pops[nodes].sum() / ideal - 1.0) <= tol + 1e-9, d


def _sealed_grid():
    """An 8 x 8 grid, four vertical strips of 16. County 0 is the top-left
    4 x 4 block (r = 1: an exact fit of one district) and is split between
    strips 0 and 1; county 1 is the rest (r = 3)."""
    g = _grid(8, 8)
    pops = np.ones(64)
    rows, cols = np.divmod(np.arange(64), 8)
    county = np.where((rows < 4) & (cols < 4), 0, 1).astype(np.int32)
    plan = (cols // 2).astype(np.int32)
    return g, pops, county, plan


def test_one_repair_seals_a_county_on_a_toy_grid():
    g, pops, county, plan = _sealed_grid()
    k, ideal, tol = 4, 16.0, 0.05
    ctx = GraphContext(g)
    tally = CR.RuleTally(county, pops, k, ideal, LEGAL, plan)
    assert tally.kind[0] == CR.EXACT and tally.need[0] == 1
    assert tally.viol[0] > 0
    rc = RP.RepairContext(ctx, county, pops)
    np.random.seed(0)
    stats = {}
    new = RP.propose_repair(rc, plan, tally, ideal, tol, _stats=stats)
    assert new is not None and stats["valid"] == 1
    _check_plan(g, new, pops, k, ideal, tol)
    after = CR.RuleTally(county, pops, k, ideal, LEGAL, new)
    assert after.viol[stats["target"]] == 0
    assert after.V < tally.V
    # The tally was left as it was found.
    assert tally.V == CR.count_violations(plan, county, pops, k, ideal, LEGAL)
    # The plan the test started from is untouched.
    assert np.array_equal(plan, (np.arange(64) % 8 // 2))


def test_the_cache_knows_each_countys_precincts_and_internal_edges():
    g, pops, county, _plan = _sealed_grid()
    rc = RP.RepairContext(GraphContext(g), county, pops)
    assert rc.n_counties == 2
    assert np.array_equal(rc.nodes_of(0), np.flatnonzero(county == 0))
    eu, ev = rc.internal_edges(0)
    assert len(eu) == 24                        # a 4 x 4 grid's edges
    assert (county[eu] == 0).all() and (county[ev] == 0).all()
    eu, ev = rc.internal_edges(1)
    assert (county[eu] == 1).all() and (county[ev] == 1).all()


def _random_case(rng, w=12, h=12, k=4, n_counties=6, tol=0.10):
    import networkx as nx

    from mosaic.recom import create_initial_partition
    g = _grid(w, h)
    nxg = nx.convert_node_labels_to_integers(nx.grid_2d_graph(h, w))
    pops = rng.integers(1, 3, w * h).astype(np.float64)
    rows, cols = np.divmod(np.arange(w * h), w)
    seeds = rng.choice(w * h, n_counties, replace=False)
    dist = (np.abs(rows[:, None] - rows[seeds][None, :])
            + np.abs(cols[:, None] - cols[seeds][None, :]))
    county = dist.argmin(axis=1).astype(np.int32)
    plan = create_initial_partition(nxg, pops, k, tol, tolerance_start=tol,
                                    seed=int(rng.integers(1 << 30)))
    return g, pops, county, plan.astype(np.int32)


def test_a_repair_never_raises_v_elsewhere_and_keeps_every_district_legal():
    rng = np.random.default_rng(21)
    valid = refused = 0
    kinds_fixed = set()
    for trial in range(80):
        g, pops, county, plan = _random_case(rng)
        k, tol = 4, 0.10
        ideal = pops.sum() / k
        ctx = GraphContext(g)
        tally = CR.RuleTally(county, pops, k, ideal, LEGAL, plan)
        if tally.V == 0:
            continue
        rc = RP.RepairContext(ctx, county, pops)
        before = tally.viol.copy()
        for _ in range(4):
            np.random.seed(int(rng.integers(1 << 30)))
            stats = {}
            new = RP.propose_repair(rc, plan, tally, ideal, tol, _stats=stats)
            assert np.array_equal(tally.viol, before)      # left as found
            if new is None:
                refused += 1
                continue
            valid += 1
            c = stats["target"]
            kinds_fixed.add(int(tally.kind[c]))
            _check_plan(g, new, pops, k, ideal, tol)
            after = CR.RuleTally(county, pops, k, ideal, LEGAL, new)
            raised = after.viol > before
            raised[c] = False
            assert not raised.any(), (trial, c)
            assert after.V < tally.V
            assert after.V == CR.brute_force_violations(
                new, county, pops, ideal, LEGAL)
    # The test has teeth: repairs of more than one class were produced.
    assert valid >= 20, (valid, refused)
    assert len(kinds_fixed) >= 2, kinds_fixed


def test_a_repair_is_refused_when_it_would_cost_another_county():
    """A proposal that lowers the target's count but raises another's is
    given up, whatever the geometry: checked against the rule's tally."""
    g, pops, county, plan = _sealed_grid()
    k, ideal, tol = 4, 16.0, 0.05
    # Three counties: the 4 x 4 block (0), the top-right block (1) and the
    # bottom half (2, r = 2).
    rows, cols = np.divmod(np.arange(64), 8)
    county = np.where(rows >= 4, 2, np.where(cols < 4, 0, 1)).astype(np.int32)
    tally = CR.RuleTally(county, pops, k, ideal, LEGAL, plan)
    rc = RP.RepairContext(GraphContext(g), county, pops)
    # Force the move to hand back a plan that seals county 0 as district 0
    # but shares county 1 among the other three (its count rises from 1 to
    # 2), while county 2 keeps its two crossing districts.
    bad = np.where(county == 0, 0,
                   np.where(rows < 4, 1 + cols % 3,
                            np.where(cols < 4, 2, 3))).astype(np.int32)
    bad[4 * 8 + 7] = 1                  # so district 1 crosses into county 2
    before = CR.RuleTally(county, pops, k, ideal, LEGAL, bad)
    assert before.viol[0] == 0 and before.viol[1] > tally.viol[1]
    import mosaic.recom.repair as mod
    saved = mod._repair_exact_or_surplus
    mod._repair_exact_or_surplus = lambda *a, **kw: bad
    try:
        for seed in range(20):
            np.random.seed(seed)
            stats = {}
            new = RP.propose_repair(rc, plan, tally, ideal, tol, _stats=stats)
            if stats["target"] == 0:
                break
        else:
            pytest.fail("county 0 was never the target")
        assert new is None and stats["refused"] == 1
    finally:
        mod._repair_exact_or_surplus = saved
    assert tally.V == CR.count_violations(plan, county, pops, k, ideal, LEGAL)


def test_no_repair_is_proposed_without_violations():
    g, pops, county, _plan = _sealed_grid()
    k, ideal = 4, 16.0
    plan = np.where(county == 0, 0, 1 + (np.arange(64) // 8 >= 4) * 1
                    + (np.arange(64) % 8 >= 4) * 1).astype(np.int32)
    # Three outside districts: rows 0-3 cols 4-7; rows 4-7 cols 0-3; rows
    # 4-7 cols 4-7 -- all of 16 and whole.
    plan = np.where(county == 0, 0, np.where(np.arange(64) // 8 < 4, 1,
                    np.where(np.arange(64) % 8 < 4, 2, 3))).astype(np.int32)
    tally = CR.RuleTally(county, pops, k, ideal, LEGAL, plan)
    assert tally.V == 0
    rc = RP.RepairContext(GraphContext(g), county, pops)
    state = np.random.get_state()
    stats = {}
    assert RP.propose_repair(rc, plan, tally, ideal, 0.05, _stats=stats) is None
    assert stats == {}                                  # nothing drawn
    after = np.random.get_state()
    assert np.array_equal(state[1], after[1]) and state[2] == after[2]


def test_the_rate_follows_the_phases_and_slows_when_attempts_are_slow():
    rate = RP.RepairRate(0.25)
    assert rate.probability(CR.FREE, 10, 100, 200) == 0.0
    assert rate.probability(CR.RAMP, 100, 100, 200) == pytest.approx(0.02)
    assert rate.probability(CR.RAMP, 150, 100, 200) == pytest.approx(0.135)
    assert rate.probability(CR.RAMP, 200, 100, 200) == pytest.approx(0.25)
    assert rate.probability(CR.LOCK, 500, 100, 200) == pytest.approx(0.25)
    assert RP.RepairRate(0.0).probability(CR.LOCK, 500, 100, 200) == 0.0
    # Cheap attempts leave the rate alone; slow ones lower it, with a line
    # to log, and the rate stays lowered.
    for _ in range(RP.RATE_CHECK_EVERY):
        assert rate.observe(5.0) is None
    assert rate.scale == 1.0
    note = None
    for _ in range(RP.RATE_CHECK_EVERY):
        note = rate.observe(200.0) or note
    assert note and "lowering the repair rate" in note
    assert rate.scale == pytest.approx(0.25)
    assert rate.probability(CR.LOCK, 500, 100, 200) == pytest.approx(0.0625)


def test_the_log_counts_the_last_ten_thousand_iterations():
    log = RP.RepairLog(window=100)
    log.tried_at(10, False)
    log.tried_at(20, True)
    log.accepted_at()
    log.tried_at(150, True)
    assert log.counts(110) == (2, 2, 1)
    assert log.counts(121) == (1, 1, 0)
    assert (log.tried, log.valid, log.accepted) == (3, 2, 1)


def test_the_perf_log_has_the_repair_columns(tmp_path):
    import csv
    for name in ("repair_proposed", "repair_valid", "repair_accepted",
                 "repair_attempts", "repair_V_drop", "repair_ms"):
        assert name in PF.COLUMNS
    log = PF.open_perf_log(tmp_path, "t", {}, window=0.0)
    if not log.enabled:
        pytest.skip("performance log disabled in this environment")
    log.proposed(PF.REPAIR, True)
    log.proposed(PF.REPAIR, False)
    log.accepted(PF.REPAIR)
    log.repaired(3)
    log.row(iteration=10)
    log.row(iteration=20)
    log.close(iteration=20)
    rows = list(csv.DictReader(open(log.path, encoding="utf-8")))
    assert [(r["repair_attempts"], r["repair_valid"], r["repair_accepted"],
             r["repair_V_drop"]) for r in rows[:2]] == [
        ("2", "1", "1", "3"), ("0", "0", "0", "0")]
