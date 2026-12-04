"""Re-anchored weights: holding a goal's standing as the penalties shrink.

``mosaic.reanchor`` is a pure function of one closed epoch and the user's own
weights, so the first half of this pins it down on covariances whose answer is
known by construction. The second half runs the real loop on the bundled North
Carolina sample, with no display anywhere: that the default is the run Mosaic
always made, that the chain is continuous across a re-anchor, and that the
best plan is still judged on the weights the person set.
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mosaic import collinearity as CL
from mosaic import reanchor as RA
from mosaic.gui.state import AlgorithmStatus
from mosaic.history import SCORE, steer_weight_series
from mosaic.recom.annealing import AnnealingConfig
from mosaic.scoring.score import ScoreConfig
from mosaic.scoring.terms import plan_terms

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


def _epoch(terms, weights, cov, levels, *, n=20_000, seed=0, iteration=500):
    """A closed epoch whose covariance and mean levels are what was asked
    for, to the sampling error of ``n`` draws."""
    log = CL.DeltaLog(terms, epoch=100)
    rows = np.random.default_rng(seed).multivariate_normal(
        np.zeros(len(terms)), np.asarray(cov, dtype=np.float64), size=n)
    offset = np.array([levels[t] for t in terms], dtype=np.float64)
    for i, row in enumerate(rows):
        log.observe(row, i % 2 == 0, "recom2", level=row + offset)
    return log.close(iteration, weights)


def _achieved(report, weights) -> dict[str, float]:
    """The influence shares a weight vector actually gets on an epoch."""
    names = report.all.terms
    w = np.array([weights[t] for t in names], dtype=np.float64)
    cov = np.asarray(report.all.cov, dtype=np.float64)
    return dict(zip(names, CL.influence_shares(cov, w), strict=True))


# ── Level mode ───────────────────────────────────────────────────────────────

def test_level_mode_holds_each_goals_contribution():
    """Gamma 1: a penalty that halved gets twice the weight, so
    weight * penalty is where it started."""
    base = {"a": 1.0, "b": 10.0}
    start = {"a": 200.0, "b": 50.0}
    mean = {"a": 100.0, "b": 50.0}       # a halved, b did not move
    want = RA.level_weights(base, start, mean, 1.0)
    assert want["a"] == pytest.approx(2.0)
    assert want["b"] == pytest.approx(10.0)
    for term in base:
        assert want[term] * mean[term] == pytest.approx(base[term] * start[term])


@pytest.mark.parametrize("gamma,ratio", [(1.0, 2.0), (0.5, 2.0 ** 0.5),
                                         (0.0, 1.0), (-1.0, 0.5)])
def test_gamma_scales_the_correction_and_can_reverse_it(gamma, ratio):
    want = RA.level_weights({"a": 1.0}, {"a": 100.0}, {"a": 50.0}, gamma)
    assert want["a"] == pytest.approx(ratio)


def test_a_penalty_at_the_floor_keeps_its_weight():
    """A score driven to nothing has no level left to measure, so it is held
    rather than handed an unbounded weight for the clamp to catch."""
    assert RA.level_weights({"a": 3.0}, {"a": 100.0}, {"a": 0.0},
                            1.0)["a"] == 3.0
    # ... and so does one whose starting plan was already perfect on it.
    assert RA.level_weights({"a": 3.0}, {"a": 0.0}, {"a": 5.0},
                            1.0)["a"] == 3.0


# ── Influence mode ───────────────────────────────────────────────────────────

def test_the_influence_solve_reaches_the_target_shares():
    """The whole point: the stationary condition of
    0.5 w'Cw - sum s_k ln w_k is w_k (C w)_k = s_k, so the solved weights'
    influence shares *are* the targets."""
    terms = ("a", "b", "c")
    cov = [[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.5]]
    levels = {"a": 100.0, "b": 50.0, "c": 20.0}
    base = {"a": 1.0, "b": 2.0, "c": 5.0}
    start = {"a": 200.0, "b": 60.0, "c": 25.0}
    report = _epoch(terms, base, cov, levels)

    targets = RA.target_shares(base, start)
    # Damping 1 and a wide band, so this is the solve and nothing else.
    result = RA.reanchor("influence", base, dict(base), start, report,
                         damping=1.0, clamp=1000.0)
    got = _achieved(report, result.weights)
    for term in terms:
        assert got[term] == pytest.approx(targets[term], abs=1e-6)


def test_the_solve_does_not_oscillate_where_the_goals_conflict():
    """The case a multiplicative share-ratio feedback rule rings on: two
    strongly anticorrelated terms. Minimizing one convex function settles,
    and settling means the second pass does not move."""
    terms = ("a", "b", "c")
    cov = [[1.0, -0.9, 0.2], [-0.9, 1.0, 0.1], [0.2, 0.1, 1.0]]
    levels = {"a": 40.0, "b": 40.0, "c": 40.0}
    base = {"a": 1.0, "b": 1.0, "c": 1.0}
    start = {"a": 50.0, "b": 50.0, "c": 50.0}
    report = _epoch(terms, base, cov, levels, seed=4)

    first = RA.reanchor("influence", base, dict(base), start, report,
                        damping=1.0, clamp=1000.0)
    second = RA.reanchor("influence", base, dict(first.weights), start, report,
                         damping=1.0, clamp=1000.0)
    for term in terms:
        assert second.weights[term] == pytest.approx(first.weights[term],
                                                     rel=1e-6)


def test_damping_moves_part_of_the_way_in_log_space():
    terms = ("a", "b")
    cov = [[1.0, 0.0], [0.0, 1.0]]
    levels = {"a": 40.0, "b": 40.0}
    base = {"a": 1.0, "b": 1.0}
    start = {"a": 100.0, "b": 25.0}
    report = _epoch(terms, base, cov, levels, seed=6)
    full = RA.reanchor("influence", base, dict(base), start, report,
                       damping=1.0, clamp=1000.0)
    half = RA.reanchor("influence", base, dict(base), start, report,
                       damping=0.5, clamp=1000.0)
    for term in terms:
        # A ratio halved in log space is the geometric mean of the two ends.
        want = (base[term] * full.relative[term] * base[term]) ** 0.5
        assert half.relative[term] * base[term] == pytest.approx(want,
                                                                 rel=1e-6)
    assert RA.reanchor("influence", base, dict(base), start, report,
                       damping=0.0, clamp=1000.0).weights == pytest.approx(
        base)


# ── The band and the rescale ─────────────────────────────────────────────────

def test_the_clamp_holds_however_far_the_penalties_moved():
    """A weight may not end up outside the band around the one the person
    set, whatever the schedule would otherwise ask for. The band is on the
    ratio to their weight; the common rescale afterwards multiplies every
    weight alike and so does not move any ratio."""
    terms = ("a", "b")
    cov = [[1.0, 0.0], [0.0, 1.0]]
    levels = {"a": 2.0, "b": 100.0}
    base = {"a": 1.0, "b": 1.0}
    # a collapsed by a factor of 500 and b grew tenfold: level mode would ask
    # for x500 and x0.1.
    start = {"a": 1000.0, "b": 10.0}
    report = _epoch(terms, base, cov, levels, seed=8)
    result = RA.reanchor("level", base, dict(base), start, report, gamma=1.0,
                         clamp=4.0, damping=1.0)
    assert result.relative["a"] == pytest.approx(4.0)
    assert result.relative["b"] == pytest.approx(0.25)
    for term in terms:
        assert result.weights[term] == pytest.approx(
            base[term] * result.relative[term] * result.scale)


def test_the_rescale_holds_the_steering_total():
    """What makes the temperature need no rescale: the magnitude of the total
    the chain compares is unchanged, only its composition."""
    terms = ("a", "b", "c")
    cov = [[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.5]]
    levels = {"a": 100.0, "b": 50.0, "c": 20.0}
    base = {"a": 1.0, "b": 2.0, "c": 5.0}
    start = {"a": 300.0, "b": 20.0, "c": 60.0}
    report = _epoch(terms, base, cov, levels, seed=10)
    for mode in ("level", "influence"):
        result = RA.reanchor(mode, base, dict(base), start, report,
                             damping=0.7, clamp=4.0)
        before = sum(base[t] * report.mean_penalty[t] for t in terms)
        after = sum(result.weights[t] * report.mean_penalty[t] for t in terms)
        assert after == pytest.approx(before, rel=1e-12)
        assert result.steer_total == pytest.approx(before)


def test_an_inactive_term_keeps_its_weight():
    """No movement, nothing to measure, nothing to hold."""
    terms = ("a", "still", "b")
    base = {"a": 1.0, "still": 7.0, "b": 1.0}
    start = {"a": 100.0, "still": 100.0, "b": 100.0}
    log = CL.DeltaLog(terms, epoch=100)
    rows = np.random.default_rng(12).multivariate_normal(
        [0.0, 0.0], [[1.0, 0.2], [0.2, 1.0]], size=2_000)
    for i, row in enumerate(rows):
        delta = np.array([row[0], 0.0, row[1]])
        log.observe(delta, i % 2 == 0, "recom2",
                    level=delta + np.array([50.0, 100.0, 50.0]))
    report = log.close(100, base)
    assert report.all.inactive == ("still",)

    result = RA.reanchor("influence", base, dict(base), start, report,
                         damping=1.0, clamp=1000.0)
    assert "still" in result.held
    assert result.relative["still"] == pytest.approx(1.0)


def test_mode_off_and_an_empty_epoch_do_nothing():
    base = {"a": 1.0}
    report = _epoch(("a",), base, [[1.0]], {"a": 50.0}, n=500)
    assert RA.reanchor("off", base, dict(base), {"a": 50.0}, report) is None
    assert RA.reanchor("level", base, dict(base), {"a": 50.0}, None) is None
    assert RA.reanchor("level", {}, {}, {}, report) is None


# ── A real run ───────────────────────────────────────────────────────────────

K = 8
TOL = 0.05
SEED = 1
START = ScoreConfig(weight_holistic_compactness=50.0)

# What a plain 400-iteration run reaches, transcribed from
# tests/test_live_reweight.py. Re-anchoring off has to leave that chain
# exactly where it was: same weights, same proposals, same acceptances.
GOLDEN = {
    "current_score": 2413.2742827776974,
    "best_score": 2084.093199848716,
    "best_iteration": 183,
    "current_iteration": 400,
    "cut_edges": 411,
}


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
        county_col=inspection.hint_county_col,
        elections=[inspection.hint_election] if inspection.hint_election else [],
        demographics=inspection.hint_race)
    assert algo.complete_load(inspection, config), state.error_message
    return algo


def _arm(runner, score_config, *, mode="off", iterations=400, gamma=1.0,
         clamp=4.0, damping=0.5, annealing=False, launch_watch_iter=250,
         guide_fraction=0.9):
    state = runner.state
    state.reset_run()
    state.update(
        num_districts=K, pop_tolerance=TOL, max_iterations=iterations,
        seed=SEED, score_config=score_config,
        annealing_config=AnnealingConfig(
            enabled=annealing, launch_watch=annealing,
            launch_watch_iter=launch_watch_iter,
            guide_fraction=guide_fraction),
        tolerance_ratchet_mode="off", tree_mode="compiled",
        county_bias_enabled=False, county_bias=5.0,
        n3_probability=0.0, n3_max_attempts_per_stage=20,
        flip_enabled=False, flip_midpoint=0.835,
        reanchor_mode=mode, reanchor_gamma=gamma, reanchor_clamp=clamp,
        reanchor_damping=damping,
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    return state


def test_off_is_the_run_it_always_was(runner, tmp_path, monkeypatch):
    """Bit-identical, not merely close: with the mode off the two configs are
    one object, so the score on screen is score_plan's own number rather than
    a re-summation of it, and nothing in the chain is re-derived."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    state = _arm(runner, START, mode="off")
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert state.current_score == GOLDEN["current_score"]
    assert state.best_score == GOLDEN["best_score"]
    assert state.best_iteration == GOLDEN["best_iteration"]
    assert state.current_iteration == GOLDEN["current_iteration"]
    assert state.current_cut_edges == GOLDEN["cut_edges"]
    # Not a reweight: nothing was marked, nothing was counted.
    assert state.reweight_count == 0
    assert state.history.marks() == ()
    # Four hundred iterations is shorter than one epoch, so nothing was
    # steered and no steering series exists; the epoch the run closes on its
    # way out reports the weights the user set.
    assert not state.history.has(steer_weight_series("holistic_compactness"))
    assert state.collinearity.weights["holistic_compactness"] == 50.0


@pytest.mark.parametrize("mode", ["level", "influence"])
def test_the_steering_total_is_continuous_across_a_re_anchor(runner, mode,
                                                             tmp_path,
                                                             monkeypatch):
    """The weights change, the magnitude of what the chain compares does not.
    That is what lets the temperature stay as it is."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    seen: list[tuple[float, float]] = []
    from mosaic.gui import runner as R

    real = R.RA.reanchor

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        if result is not None:
            steer = args[2]
            epoch = args[4]
            before = sum(float(w) * epoch.mean_penalty.get(t, 0.0)
                         for t, w in steer.items())
            after = sum(result.weights[t] * epoch.mean_penalty.get(t, 0.0)
                        for t in result.weights)
            seen.append((before, after))
        return result

    monkeypatch.setattr(R.RA, "reanchor", spy)
    state = _arm(runner, ScoreConfig(weight_holistic_compactness=50.0,
                                     weight_holistic_splitting=25.0,
                                     weight_pop_deviation=1.0),
                 mode=mode, iterations=3000, annealing=True)
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert seen, "the run never re-anchored"
    for before, after in seen:
        assert after == pytest.approx(before, rel=1e-9)

    # The weights did move, and are recorded per term.
    series = steer_weight_series("holistic_compactness")
    _it, values = state.history.columns((series,))
    steps = np.unique(values[series][~np.isnan(values[series])])
    assert len(steps) > 1
    assert all(50.0 / 4.0 - 1e-6 <= s <= 50.0 * 4.0 + 1e-6 for s in steps)
    # And none of it is a reweight: the run is still replayable from its seed.
    assert state.reweight_count == 0
    assert state.history.marks() == ()


def test_the_best_plan_is_judged_on_the_weights_you_set(runner, tmp_path,
                                                        monkeypatch):
    """Not on the ones the schedule is steering with. The score on screen,
    the Score chart and the best plan all read the user's own weights."""
    from mosaic.scoring import score_plan

    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    base = ScoreConfig(weight_holistic_compactness=50.0,
                       weight_holistic_splitting=25.0,
                       weight_pop_deviation=1.0)
    state = _arm(runner, base, mode="influence", iterations=3000,
                 annealing=True)
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert state.score_config is base          # never replaced

    best = state.best_assignment.copy()
    kwargs, _cache = runner._prepare_scoring(base, best)
    ps = score_plan(runner.graph_ctx.compute_cut_edges(best), base,
                    assignment=best, **kwargs)
    assert state.best_score == pytest.approx(ps.total)
    assert sum(t.contribution for t in plan_terms(ps, base)) == pytest.approx(
        state.best_score)
    # The chain was steered somewhere else, so the two really do differ.
    _it, values = state.history.columns(
        (steer_weight_series("holistic_compactness"),))
    steered = values[steer_weight_series("holistic_compactness")]
    assert float(steered[~np.isnan(steered)][-1]) != 50.0
    # The Score series is the user's own score, ending at the current plan's.
    _it, values = state.history.columns((SCORE,), with_tail=True)
    assert float(values[SCORE][-1]) == pytest.approx(state.current_score)
    assert state.current_score >= state.best_score


def test_adaptation_waits_for_the_opening_and_stops_at_the_guide_point(
        runner, tmp_path, monkeypatch):
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    at: list[int] = []
    from mosaic.gui import runner as R

    real = R.RA.reanchor

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        if result is not None:
            at.append(args[4].iteration)
        return result

    monkeypatch.setattr(R.RA, "reanchor", spy)
    # Epochs of 500 over 4,000 iterations; the guide point is at 2,000 and
    # the opening runs to 600.
    state = _arm(runner, ScoreConfig(weight_holistic_compactness=50.0,
                                     weight_pop_deviation=1.0),
                 mode="level", iterations=4000, annealing=True,
                 launch_watch_iter=600, guide_fraction=0.5)
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert at, "the run never re-anchored"
    assert min(at) > 600, at
    assert max(at) < 2000, at


def test_a_manual_reweight_restarts_the_anchor_from_the_new_weights(
        runner, tmp_path, monkeypatch):
    """The user's weights are what re-anchoring holds, so replacing them
    replaces the anchor -- and the band is measured against the new ones."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    state = _arm(runner, ScoreConfig(weight_holistic_compactness=50.0,
                                     weight_pop_deviation=1.0),
                 mode="level", iterations=6000, annealing=True,
                 launch_watch_iter=250)
    thread = threading.Thread(target=runner.run_algorithm, daemon=True,
                              name="algo-reanchor")
    thread.start()
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline and state.current_iteration < 1200:
        if state.status is AlgorithmStatus.ERROR:
            break
        time.sleep(0.01)
    assert state.current_iteration >= 1200, state.error_message
    edited = ScoreConfig(weight_holistic_compactness=10.0,
                         weight_pop_deviation=4.0)
    state.request_reweight(edited)
    while time.monotonic() < deadline and state.reweight_count != 1:
        time.sleep(0.01)
    assert state.reweight_count == 1
    while time.monotonic() < deadline and state.current_iteration < 3000:
        time.sleep(0.01)
    state.request_stop()
    thread.join(timeout=120.0)
    assert not thread.is_alive()
    assert state.status is not AlgorithmStatus.ERROR, state.error_message
    assert state.score_config is edited

    series = steer_weight_series("holistic_compactness")
    iters, values = state.history.columns((series,))
    mark = state.history.marks()[0]
    after = values[series][iters > mark]
    after = after[~np.isnan(after)]
    assert len(after), "nothing was recorded after the reweight"
    # Banded against the edited weight of 10, not the original 50.
    assert all(10.0 / 4.0 - 1e-6 <= w <= 10.0 * 4.0 + 1e-6 for w in after), \
        np.unique(after)


# ── The settings ─────────────────────────────────────────────────────────────

def test_the_settings_travel_in_a_preset():
    """A schedule, but one whose meaning is only legible against the weights
    in the same file, which is why it rides with them."""
    from mosaic.county_rule import CountyRuleConfig
    from mosaic.presets import (
        default_preset,
        dumps_preset,
        parse_preset,
        run_settings,
        validate_preset,
    )

    preset = default_preset()
    assert run_settings(preset)["reanchor_mode"] == "off"
    preset["reanchor"] = {"mode": "influence", "gamma": -0.5, "clamp": 8.0,
                          "damping": 0.25}
    text = dumps_preset(preset)
    assert "[reanchor]" in text
    back, warnings = parse_preset(__import__("tomllib").loads(text))
    assert not warnings
    assert back["reanchor"] == preset["reanchor"]
    assert run_settings(back) == {
        "county_bias_enabled": False, "county_bias": 5.0,
        "reanchor_mode": "influence", "reanchor_gamma": -0.5,
        "reanchor_clamp": 8.0, "reanchor_damping": 0.25,
        "county_rule": CountyRuleConfig()}

    for bad in ({"gamma": 2.0}, {"clamp": 0.5}, {"damping": 1.5},
                {"mode": "sideways"}):
        spoiled = default_preset()
        spoiled["reanchor"].update(bad)
        with pytest.raises(ValueError):
            validate_preset(spoiled)


def test_a_preset_written_before_this_existed_still_loads():
    from mosaic.presets import PRESET_MARKER, PRESET_VERSION, parse_preset

    back, warnings = parse_preset({PRESET_MARKER: PRESET_VERSION,
                                   "cut_edges": {"enabled": True}})
    assert not warnings
    assert back["reanchor"]["mode"] == "off"


def test_the_settings_are_locked_during_a_run(app):
    """They are frozen at run start, like the cooling schedule and the
    Tolerance Ratchet, so "weights apply now" does not read as "anything
    applies now"."""
    import dearpygui.dearpygui as dpg

    widgets = ("_reanchor_mode", "_reanchor_gamma", "_reanchor_clamp",
               "_reanchor_damping")
    assert all(w in app._RUN_LOCKED_WIDGETS for w in widgets)
    real = app._live_run_active
    try:
        app._live_run_active = lambda: True
        app._sync_run_locked_controls()
        for name in widgets:
            item = getattr(app, name)
            assert not dpg.get_item_configuration(item)["enabled"], name
    finally:
        app._live_run_active = real
        app._sync_run_locked_controls()
    for name in widgets:
        assert dpg.get_item_configuration(getattr(app, name))["enabled"], name


def test_the_mode_reaches_the_run_from_the_widgets(app):
    """The settings popup, through _apply_preset and the run-settings push,
    to shared state."""
    import dearpygui.dearpygui as dpg

    from mosaic.presets import default_preset

    preset = default_preset()
    preset["reanchor"] = {"mode": "level", "gamma": 0.75, "clamp": 6.0,
                          "damping": 0.4}
    app._apply_preset(preset)
    assert dpg.get_value(app._reanchor_mode) == "Level"
    assert dpg.is_item_shown("reanchor_controls")
    # The sliders are float32, so the values come back within a round trip
    # of what went in -- which parse_preset accepts and nothing else does.
    got = app._preset_from_widgets()["reanchor"]
    assert got["mode"] == "level"
    for key in ("gamma", "clamp", "damping"):
        assert got[key] == pytest.approx(preset["reanchor"][key], rel=1e-6)
    try:
        assert app._capture_run_settings()
        assert app.state.get("reanchor_mode") == ("level",)
        assert app.state.reanchor_gamma == pytest.approx(0.75)
        assert app.state.reanchor_clamp == pytest.approx(6.0)
        assert app.state.reanchor_damping == pytest.approx(0.4)
    finally:
        app._apply_preset(default_preset())
        assert not dpg.is_item_shown("reanchor_controls")


# ── A reweight that changes which scores are on ──────────────────────────────

GEOGRAPHY = {
    "Polsby-Popper": ("weight_polsby_popper",),
    "Reock": ("weight_reock",),
    "Compactness": ("weight_holistic_compactness",),
    "Cut Edges": ("weight_cut_edges",),
    "County Congruence": ("weight_holistic_splitting",),
    "Classic Splitting": ("weight_county_excess", "weight_county_unified"),
}
ALL_GEOGRAPHY = dict(
    weight_polsby_popper=25.0, weight_reock=25.0,
    weight_holistic_compactness=50.0, weight_cut_edges=1.0,
    weight_holistic_splitting=25.0, weight_county_excess=5.0,
    weight_county_unified=5.0)


def _reweight_at(state, iteration, config):
    """Hand the running chain ``config`` at a fixed iteration, the way the
    interface does when a score is switched mid-run, but repeatably."""
    take = state.take_control
    sent = []

    def control():
        stop, pause, pending = take()
        if not sent and state.current_iteration >= iteration:
            sent.append(True)
            pending = config
        return stop, pause, pending
    state.take_control = control
    return lambda: state.__dict__.pop("take_control", None)


def _spy_on_reanchor(monkeypatch):
    import mosaic.gui.runner as R
    real = R.RA.reanchor
    seen = []

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        if result is not None:
            seen.append(result)
        return result
    monkeypatch.setattr(R.RA, "reanchor", spy)
    return seen


@pytest.mark.parametrize("mode", ["level", "influence"])
@pytest.mark.parametrize("name", list(GEOGRAPHY))
def test_reanchoring_survives_each_geography_score_being_switched_off(
        runner, tmp_path, monkeypatch, name, mode):
    """Switching a score off mid-run (or folding Polsby-Popper and Reock into
    Compactness, which is the same thing to the chain) used to leave it in
    the run's term list, and the next re-anchor then asked for a weight the
    new configuration no longer had: KeyError: 'polsby_popper'."""
    from mosaic.scoring.terms import TERM_WEIGHT_FIELD, term_weights

    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    seen = _spy_on_reanchor(monkeypatch)
    without = replace(ScoreConfig(**ALL_GEOGRAPHY),
                      **dict.fromkeys(GEOGRAPHY[name], 0.0))
    state = _arm(runner, ScoreConfig(**ALL_GEOGRAPHY), mode=mode,
                 iterations=3000, annealing=True)
    undo = _reweight_at(state, 300, without)
    try:
        runner.run_algorithm()
    finally:
        undo()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert state.reweight_count == 1
    assert seen, "the run never re-anchored"
    live = set(term_weights(without))
    gone = {key for key, field in TERM_WEIGHT_FIELD.items()
            if field in GEOGRAPHY[name]}
    assert gone and not gone & live
    # Every re-anchor after the switch names exactly the scores still on.
    assert set(seen[-1].weights) == live
    # And the epoch log followed: the newest report covers those scores only.
    assert set(state.collinearity.weights) == live
    logs = sorted((tmp_path / "output" / "run_logs").glob("*_collinearity*.csv"))
    assert len(logs) == 2               # one per term list, each a rectangle
    for path, keys in zip(logs, (set(term_weights(ScoreConfig(**ALL_GEOGRAPHY))),
                                 live), strict=True):
        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert {c[:-len("_weight")] for c in header
                if c.endswith("_weight")} == keys


def test_a_score_switched_on_mid_run_is_steered_and_charged(
        runner, tmp_path, monkeypatch):
    """The other direction failed quietly: the new score was missing from the
    term list, so a re-anchor rebuilt the plan's steering total without it."""
    import mosaic.gui.runner as R
    from mosaic.scoring.terms import term_weights

    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    seen = _spy_on_reanchor(monkeypatch)
    totals = []
    real_replace = R.replace

    def spy_replace(obj, **changes):
        out = real_replace(obj, **changes)
        if set(changes) == {"total"}:
            # What the plan costs under the weights just chosen: every score
            # that is on, at its new weight. (A penalty does not depend on
            # the weight, so reading them under `more` is exact.)
            owed = sum(seen[-1].weights[term.key] * term.penalty
                       for term in plan_terms(obj, more))
            totals.append((out.total, owed))
        return out
    monkeypatch.setattr(R, "replace", spy_replace)

    start = ScoreConfig(weight_holistic_compactness=50.0,
                        weight_pop_deviation=1.0)
    more = replace(start, weight_holistic_splitting=25.0,
                   weight_polsby_popper=25.0)
    state = _arm(runner, start, mode="level", iterations=3000, annealing=True)
    undo = _reweight_at(state, 300, more)
    try:
        runner.run_algorithm()
    finally:
        undo()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message
    assert set(seen[-1].weights) == set(term_weights(more))
    # The steering total a re-anchor writes covers every score that is on.
    # Without the two new ones in the term list it left them out.
    assert totals
    for written, owed in totals:
        assert written == pytest.approx(owed, rel=1e-9)
