"""Texas House county rule: the violation count, the phases, and what the
run does with them (mosaic.county_rule)."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import pytest

from mosaic import county_rule as CR
from mosaic.gui.state import AlgorithmStatus
from mosaic.recom.annealing import AnnealingConfig
from mosaic.scoring.score import ScoreConfig

SHAPEFILE = (Path(__file__).resolve().parents[1]
             / "shapefiles" / "North_Carolina_Simplified.shp")
needs_map = pytest.mark.skipif(not SHAPEFILE.exists(),
                               reason="sample shapefile not present")


# ── V ────────────────────────────────────────────────────────────────────────

def _random_plan(rng, n, n_counties, n_districts, *, lumpy):
    """A plan and a county map. ``lumpy`` plans follow county lines most of
    the way, so they have whole-county districts and districts inside one
    county -- the cases the rule tells apart -- not only confetti."""
    counties = np.sort(rng.integers(0, n_counties, n)).astype(np.int32)
    counties = np.unique(counties, return_inverse=True)[1].astype(np.int32)
    pops = rng.integers(0, 400, n)
    pops[rng.random(n) < 0.1] = 0           # empty precincts hold nobody
    if lumpy:
        home = rng.integers(0, n_districts, int(counties.max()) + 1)
        plan = home[counties]
        stray = rng.random(n) < 0.15
        plan[stray] = rng.integers(0, n_districts, int(stray.sum()))
    else:
        plan = rng.integers(0, n_districts, n)
    return plan.astype(np.int32), counties, pops.astype(np.int64)


def test_v_matches_a_brute_force_count_on_random_plans():
    rng = np.random.default_rng(20261204)
    seen_positive = seen_large = 0
    for trial in range(300):
        n = int(rng.integers(20, 400))
        n_districts = int(rng.integers(2, 25))
        plan, counties, pops = _random_plan(
            rng, n, int(rng.integers(1, 30)), n_districts, lumpy=trial % 2 == 0)
        ideal = pops.sum() / n_districts
        expected = CR.brute_force_violations(plan, counties, pops, ideal)
        tally = CR.RuleTally(counties, pops, n_districts, ideal, plan)
        assert tally.V == expected
        table = CR.county_table(plan, counties, pops, n_districts, ideal)
        assert sum(row["violations"] for row in table) == expected
        seen_positive += expected > 0
        seen_large += any(row["large"] for row in table)
    assert seen_positive > 100 and seen_large > 100     # the test has teeth


def test_the_running_tally_matches_brute_force_move_by_move():
    rng = np.random.default_rng(7)
    for _trial in range(40):
        n = int(rng.integers(60, 300))
        n_districts = int(rng.integers(3, 20))
        plan, counties, pops = _random_plan(
            rng, n, int(rng.integers(2, 25)), n_districts, lumpy=True)
        ideal = pops.sum() / n_districts
        tally = CR.RuleTally(counties, pops, n_districts, ideal, plan)
        for _step in range(60):
            new = plan.copy()
            # Like ReCom: two districts' precincts dealt out again; or, like
            # a flip, one precinct.
            if rng.random() < 0.7:
                a, b = rng.choice(n_districts, 2, replace=False)
                mask = (plan == a) | (plan == b)
                new[mask] = rng.choice([a, b], int(mask.sum()))
            else:
                new[rng.integers(0, n)] = rng.integers(0, n_districts)
            before = tally.V
            v = tally.move(plan, new)
            assert v == CR.brute_force_violations(new, counties, pops, ideal)
            if rng.random() < 0.5:                  # a rejected proposal
                assert tally.move(new, plan) == before
                fresh = CR.RuleTally(counties, pops, n_districts, ideal, plan)
                assert np.array_equal(tally.cells, fresh.cells)
                assert np.array_equal(tally.viol, fresh.viol)
            else:
                plan = new


def test_the_definition_on_cases_worked_by_hand():
    # Ideal 100. County 0 (pop 100, small), county 1 (pop 250, large: 3
    # districts allowed), county 2 (pop 50, small).
    counties = np.array([0, 0, 1, 1, 1, 1, 1, 2], dtype=np.int32)
    pops = np.array([50, 50, 50, 50, 50, 50, 50, 50])

    def v(plan):
        return CR.count_violations(np.array(plan, dtype=np.int32), counties,
                                   pops, 4, 100.0)

    # d0 = county 0; d1, d2 inside county 1; d3 = rest of county 1 + county 2.
    assert v([0, 0, 1, 1, 2, 2, 3, 3]) == 0
    # County 0 split between d0 and d3: one violation there, and d3 now
    # crosses out of county 2 as well, splitting nothing else.
    assert v([0, 3, 1, 1, 2, 2, 3, 3]) == 1
    # Two districts cross county 1's line (d0 and d3): one violation; county
    # 1 now touches 4 > 3: another.
    assert v([0, 0, 0, 1, 2, 2, 3, 3]) == 2
    # An empty precinct in another district is not a touch.
    pops[7] = 0
    assert v([0, 0, 1, 1, 2, 2, 3, 0]) == 0


# ── Phases ───────────────────────────────────────────────────────────────────

def test_phases_weight_and_slack_follow_the_sliders():
    s = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True, weight_start=2.0),
                        1000)
    assert (s.ramp_iter, s.lock_iter) == (300, 700)
    assert [s.phase_at(i) for i in (1, 300, 301, 700, 701, 1000)] == [
        CR.FREE, CR.FREE, CR.RAMP, CR.RAMP, CR.LOCK, CR.LOCK]
    s.begin(100, 9, 5.0)
    assert (s.phase, s.weight, s.limit) == (CR.FREE, 2.0, None)
    assert s.allows(500, 9)                        # nothing is refused in Free
    assert s.begin(301, 9, 5.0) == CR.FREE         # Free just ended
    assert (s.phase, s.cap, s.slack) == (CR.RAMP, 9, 3)
    assert s.allows(12, 9) and not s.allows(13, 9)
    s.took(7)
    assert s.cap == 7
    s.begin(500, 7, 5.0)                           # half way: sqrt(50) x
    assert s.weight == pytest.approx(2.0 * 50 ** 0.5)
    assert s.slack == 2
    s.begin(700, 7, 5.0)
    assert s.weight == pytest.approx(100.0) and s.slack == 0
    # The cap can sit below the plan; a move that does not raise V still goes.
    assert s.allows(9, 9) and not s.allows(10, 9)
    s.begin(701, 9, 5.0)
    assert s.phase == CR.LOCK and s.weight == pytest.approx(100.0)
    assert s.allows(9, 9) and s.allows(3, 9) and not s.allows(10, 9)


def test_automatic_weight_is_the_temperature_until_ramp_starts():
    s = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True), 100)
    s.begin(1, 4, 8.0)
    assert s.weight == 8.0
    s.begin(30, 4, 6.0)
    assert s.weight == 6.0
    s.begin(31, 4, 5.0)                 # frozen as Ramp starts
    s.begin(70, 4, 0.1)
    assert s.weight == pytest.approx(5.0 * 50.0)
    off = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True), 100)
    off.begin(1, 4, None)               # annealing off
    assert off.weight == 1.0


def test_a_stall_relaxes_ramp_for_a_thousand_iterations_and_never_lock():
    s = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True), 100_000)
    s.begin(69_000, 5, 1.0)             # late in Ramp: slack 1
    assert s.slack == 1 and not s.allows(7, 5)
    for _ in range(CR.STALL_REJECTS - 1):
        assert not s.refused(69_000)
    assert s.refused(69_000)            # the hundredth in a row
    s.begin(69_001, 5, 1.0)
    assert s.slack == 2 and s.allows(7, 5)
    s.begin(69_999, 5, 1.0)
    assert s.slack == 2
    relaxed = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True), 100_000)
    relaxed.begin(40_000, 5, 1.0)
    for _ in range(CR.STALL_REJECTS):
        relaxed.refused(40_000)
    relaxed.begin(40_000 + CR.STALL_RELIEF_ITERATIONS, 5, 1.0)
    assert relaxed.slack == 4
    relaxed.begin(40_000 + CR.STALL_RELIEF_ITERATIONS + 1, 5, 1.0)
    assert relaxed.slack == 3           # the relief has run out
    # A proposal that passes breaks the streak.
    for _ in range(CR.STALL_REJECTS - 1):
        s.refused(69_500)
    s.passed()
    assert not s.refused(69_500)
    # Lock: counted, never relaxed.
    s.begin(70_001, 5, 1.0)
    for _ in range(CR.STALL_REJECTS):
        s.refused(70_001)
    s.begin(70_002, 5, 1.0)
    assert s.slack == 0 and not s.allows(6, 5)
    assert s.stalls == 2


def test_a_compliant_starting_plan_begins_in_lock():
    s = CR.RuleSchedule(CR.CountyRuleConfig(enabled=True), 1000,
                        start_locked=True)
    s.begin(0, 0, 3.0)
    assert s.phase == CR.LOCK and s.ranked and s.cap == 0
    assert not s.allows(1, 0)


# ── The run ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def runner():
    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    state = SharedState()
    algo = AlgorithmRunner(state)
    inspection = inspect_shapefile(str(SHAPEFILE))
    config = ShapefileConfig(
        pop_col=inspection.hint_pop_col, id_col=inspection.hint_id_col,
        county_col=inspection.hint_county_col,
        elections=[inspection.hint_election],
        demographics=inspection.hint_race)
    assert algo.complete_load(inspection, config), state.error_message
    return algo


SCORES = ScoreConfig(weight_cut_edges=1.0, weight_dem_seats=10.0)


def _run(runner, *, rule=None, iterations=600, districts=14, seed=3,
         annealing=True, flips=False, hot_start=None, tolerance=0.05,
         record=False):
    state = runner.state
    state.reset_run()
    state.update(
        num_districts=districts, pop_tolerance=tolerance,
        max_iterations=iterations, seed=seed, shapefile_path=str(SHAPEFILE),
        score_config=SCORES,
        annealing_config=AnnealingConfig(enabled=annealing),
        tolerance_ratchet_mode="off", tree_mode="compiled",
        county_bias_enabled=False, county_bias=1.0, n3_probability=0.0,
        n3_max_attempts_per_stage=20, flip_enabled=flips, flip_midpoint=0.3,
        reanchor_mode="off",
        county_rule=rule if rule is not None else CR.CountyRuleConfig(),
        hot_start_assignment=hot_start, hot_start_locked_districts=())
    trace = []
    if record:
        # Every plan the run takes, with the phase it was taken in.
        update = state.update

        def spy(**kw):
            update(**kw)
            if "current_assignment" in kw and "current_iteration" in kw:
                trace.append((state.rule_phase, kw["current_assignment"]))
        state.update = spy
    try:
        runner.run_algorithm()
    finally:
        if record:
            del state.update
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    return (state, trace) if record else state


def _fingerprint(state):
    return (state.current_score, state.best_score, state.best_iteration,
            state.successful_steps, state.accepted_worse, state.rejected_worse,
            hashlib.sha1(state.current_assignment.tobytes()).hexdigest(),
            hashlib.sha1(state.best_assignment.tobytes()).hexdigest(),
            random.random(), float(np.random.random()))


# What `main` produced for this run before the option existed (seed 3, 14
# districts, 600 iterations, cut edges 1 + Dem seats 10, annealing on):
# scores, the accepted-move counts, both plans, and where both random
# streams were left.
GOLDEN_OFF = (
    1075.4696863510485, 1075.4696863510485, 597, 426, 202, 174,
    "1e8c68aa26cf19c36cd9c477744b073738999488",
    "1e8c68aa26cf19c36cd9c477744b073738999488",
    0.4794896155901014, 0.48041322842394274)


@needs_map
def test_off_is_the_run_it_always_was(runner, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOSAIC_PERF", "0")
    state = _run(runner)
    assert _fingerprint(state) == GOLDEN_OFF
    assert state.rule_phase == "" and state.rule_report == {}
    assert state.best_rule_V is None and state.rule_rejects == 0
    assert CR.CountyRuleConfig().enabled is False        # off by default


@needs_map
def test_v_never_increases_in_lock_over_10_000_iterations(
        runner, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOSAIC_PERF", "0")
    rule = CR.CountyRuleConfig(enabled=True, ramp_start=0.02, lock=0.06)
    state, trace = _run(runner, rule=rule, iterations=10_700, districts=40,
                        flips=True, record=True)
    ideal = runner.populations.sum() / 40
    locked = [plan for phase, plan in trace if phase == CR.LOCK]
    assert state.current_iteration - 642 >= 10_000      # Lock's length
    assert len(locked) > 300                            # and it kept moving
    counts = [CR.brute_force_violations(plan, runner.county_array,
                                        runner.populations, ideal)
              for plan in locked]
    assert all(b <= a for a, b in zip(counts, counts[1:], strict=False))
    assert counts[0] <= state.rule_report[CR.RAMP]["V"]
    assert counts[-1] == state.rule_V == state.rule_report[CR.LOCK]["V"]
    # The best plan is ranked on V first from Ramp on.
    assert state.best_rule_V == min(counts) == CR.brute_force_violations(
        state.best_assignment, runner.county_array, runner.populations, ideal)
    assert set(state.rule_report) == {CR.FREE, CR.RAMP, CR.LOCK}


@needs_map
def test_the_rule_lowers_v_and_the_score_stays_rule_free(
        runner, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOSAIC_PERF", "0")
    off = _run(runner, iterations=3000, districts=40)
    ideal = runner.populations.sum() / 40
    v_off = CR.brute_force_violations(off.best_assignment, runner.county_array,
                                      runner.populations, ideal)
    on = _run(runner, rule=CR.CountyRuleConfig(enabled=True), iterations=3000,
              districts=40)
    assert on.best_rule_V < v_off
    # best_score is the plan's own score: no rule term in it.
    from mosaic.scoring.score import score_plan
    best = on.best_assignment
    ps = score_plan(runner.graph_ctx.compute_cut_edges(best), SCORES,
                    assignment=best, **runner.score_kwargs(40, 0.05, SCORES))
    assert on.best_score == pytest.approx(ps.total, rel=1e-12)


@needs_map
def test_a_compliant_starting_plan_runs_locked_from_the_first_iteration(
        runner, tmp_path, monkeypatch):
    """Fine Tune and Start from Plan both arrive as a hot start."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOSAIC_PERF", "0")
    # Whole counties only, so V = 0 whatever the populations: a loose
    # tolerance makes such a plan easy to grow.
    start = _whole_county_plan(runner, 4)
    assert start is not None
    ideal = runner.populations.sum() / 4
    assert CR.brute_force_violations(start, runner.county_array,
                                     runner.populations, ideal) == 0
    state, trace = _run(runner, rule=CR.CountyRuleConfig(enabled=True),
                        iterations=400, districts=4, hot_start=start,
                        tolerance=0.30, record=True)
    assert state.rule_phase == CR.LOCK
    assert set(state.rule_report) == {CR.LOCK}
    assert {phase for phase, _ in trace} <= {CR.LOCK}
    assert state.rule_V == 0 and state.best_rule_V == 0
    for _, plan in trace:
        assert CR.brute_force_violations(plan, runner.county_array,
                                         runner.populations, ideal) == 0


def _whole_county_plan(runner, k):
    """k contiguous districts of whole counties within 30% of ideal, grown
    greedily over the county adjacency graph; None if no attempt works."""
    counties = runner.county_array
    ctx = runner.graph_ctx
    n_c = int(counties.max()) + 1
    pops = np.bincount(counties, weights=runner.populations, minlength=n_c)
    adj = [set() for _ in range(n_c)]
    real = ctx.real_edge_mask
    for u, v in zip(ctx.edge_u[real], ctx.edge_v[real], strict=True):
        a, b = int(counties[u]), int(counties[v])
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    ideal = pops.sum() / k
    rng = np.random.default_rng(1)
    for _attempt in range(4000):
        owner = np.full(n_c, -1)
        seeds = rng.choice(n_c, k, replace=False)
        owner[seeds] = np.arange(k)
        size = pops[seeds].copy()
        while (owner < 0).any():
            d = int(np.argmin(size))
            frontier = [c for m in np.flatnonzero(owner == d)
                        for c in adj[m] if owner[c] < 0]
            if not frontier:
                size[d] = np.inf            # boxed in; let the others grow
                if np.isinf(size).all():
                    break
                continue
            c = frontier[int(rng.integers(len(frontier)))]
            owner[c] = d
            size[d] += pops[c]
        if (owner < 0).any():
            continue
        totals = np.bincount(owner, weights=pops, minlength=k)
        if np.abs(totals / ideal - 1.0).max() < 0.28:
            return owner[counties].astype(np.int32)
    return None


# ── Settings and the log ─────────────────────────────────────────────────────

def test_the_settings_travel_in_a_preset():
    import tomllib

    from mosaic.presets import (
        default_preset,
        dumps_preset,
        parse_preset,
        run_settings,
        validate_preset,
    )
    preset = default_preset()
    assert run_settings(preset)["county_rule"] == CR.CountyRuleConfig()
    preset["county_rule"] = {"enabled": True, "ramp_start_pct": 20,
                             "lock_pct": 60, "start_weight": 1.5,
                             "end_weight": 80.0}
    text = dumps_preset(preset)
    assert "[county_rule]" in text
    back, warnings = parse_preset(tomllib.loads(text))
    assert not warnings
    assert run_settings(back)["county_rule"] == CR.CountyRuleConfig(
        enabled=True, ramp_start=0.2, lock=0.6, weight_start=1.5,
        weight_end=80.0)
    # A preset written before the option existed loads with it off.
    old = tomllib.loads(dumps_preset(default_preset()))
    del old["county_rule"]
    assert parse_preset(old)[0]["county_rule"]["enabled"] is False
    for bad in ({"ramp_start_pct": 120}, {"lock_pct": -5},
                {"end_weight": 0.5}, {"start_weight": -1.0}):
        spoiled = default_preset()
        spoiled["county_rule"].update(bad)
        with pytest.raises(ValueError):
            validate_preset(spoiled)


def test_the_perf_log_has_the_rule_columns(tmp_path):
    import csv

    from mosaic import perf as PF
    for name in ("rule_phase", "rule_V", "rule_rejects"):
        assert name in PF.COLUMNS
    log = PF.open_perf_log(tmp_path, "t", {}, window=0.0)
    if not log.enabled:
        pytest.skip("performance log disabled in this environment")
    log.row(iteration=10, rule_phase="ramp", rule_V=7, rule_rejects=12)
    log.row(iteration=20, rule_phase="lock", rule_V=5, rule_rejects=15)
    log.row(iteration=30)                               # option off: blank
    log.close(iteration=30)
    rows = list(csv.DictReader(open(log.path, encoding="utf-8")))
    assert [(r["rule_phase"], r["rule_V"], r["rule_rejects"])
            for r in rows[:3]] == [("ramp", "7", "12"), ("lock", "5", "3"),
                                   ("", "", "")]
