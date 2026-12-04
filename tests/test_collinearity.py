"""The collinearity log: are the goals one lever or several?

``mosaic.collinearity`` keeps the covariance of penalty *changes* over the
proposals of an epoch, which is the only thing the acceptance test ever looks
at. These check the four numbers it derives from that covariance against cases
whose answer is known by construction, and then that a real headless run
writes the file.

Numpy only in the first half; the last test runs the real loop on the bundled
North Carolina sample, at a small iteration count, with no display anywhere.
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mosaic import collinearity as CL
from mosaic.gui.state import AlgorithmStatus
from mosaic.history import EFFECTIVE_OBJECTIVES, influence_series
from mosaic.recom.annealing import AnnealingConfig
from mosaic.scoring.score import PlanScore, ScoreConfig
from mosaic.scoring.terms import TERM_KEYS, plan_terms

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"


def _feed(log: CL.DeltaLog, rows, *, accept=lambda i: i % 2 == 0,
          move="recom2"):
    for i, row in enumerate(rows):
        log.observe(row, accept(i), move, level=row)


def _draw(cov, n=40_000, seed=0):
    """Observations from a known covariance, mean zero."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(np.zeros(len(cov)), np.asarray(cov), size=n)


# ── The covariance ───────────────────────────────────────────────────────────

def test_a_known_covariance_comes_back():
    """Two terms correlated at 0.5, a third independent. Recovered from the
    running sums alone -- no observation is retained."""
    cov = [[4.0, 2.0, 0.0], [2.0, 3.0, 0.0], [0.0, 0.0, 1.0]]
    log = CL.DeltaLog(("a", "b", "c"), epoch=1000)
    _feed(log, _draw(cov))
    report = log.close(1000, {"a": 1.0, "b": 1.0, "c": 1.0})

    stats = report.all
    assert stats.n == 40_000
    assert stats.terms == ("a", "b", "c")
    assert stats.cov == pytest.approx(np.array(cov), abs=0.08)
    want_r = 2.0 / np.sqrt(4.0 * 3.0)
    assert stats.r("a", "b") == pytest.approx(want_r, abs=0.01)
    assert stats.r("a", "c") == pytest.approx(0.0, abs=0.02)
    assert np.allclose(np.diag(stats.corr), 1.0)
    # Three terms, one correlated pair: fewer than three directions, more
    # than two.
    assert 2.0 < stats.effective < 3.0
    # 1 / (1 - r^2) for the pair, 1 for the independent one.
    assert stats.vif["a"] == pytest.approx(1.0 / (1.0 - want_r ** 2), abs=0.05)
    assert stats.vif["c"] == pytest.approx(1.0, abs=0.01)


def test_the_epoch_starts_again_when_it_closes():
    log = CL.DeltaLog(("a", "b"), epoch=10)
    _feed(log, np.ones((5, 2)))
    assert log.n == 5
    assert not log.due(8)
    assert log.due(10)
    log.close(10, {"a": 1.0, "b": 1.0})
    assert log.n == 0
    assert log.start == 10
    assert log.due(20) and not log.due(19)
    # Nothing observed: nothing to report, and the epoch simply restarts.
    assert log.close(20, {"a": 1.0, "b": 1.0}) is None
    assert log.start == 20


def test_the_accepted_set_is_kept_apart():
    cov = [[1.0, 0.0], [0.0, 1.0]]
    log = CL.DeltaLog(("a", "b"), epoch=100)
    _feed(log, _draw(cov, n=1000), accept=lambda i: i % 4 == 0)
    report = log.close(100, {"a": 1.0, "b": 1.0})
    assert report.all.n == 1000
    assert report.accepted.n == 250
    assert report.n == 1000


def test_the_moves_are_counted_by_kind():
    log = CL.DeltaLog(("a",), epoch=100)
    for move in ("flip", "flip", "recom2", "recom3", "nonsense"):
        log.observe([1.0], True, move)
    report = log.close(100, {"a": 1.0})
    assert report.by_move == {"flip": 2, "recom2": 1, "recom3": 1}
    # An unknown move is still an observation; it is only counted nowhere.
    assert report.n == 5


def test_a_wrong_length_observation_is_refused():
    log = CL.DeltaLog(("a", "b"), epoch=10)
    with pytest.raises(ValueError):
        log.observe([1.0], True, "flip")


# ── Influence shares ─────────────────────────────────────────────────────────

def test_influence_shares_sum_to_one():
    """The decomposition of the variance of the weighted sum the optimizer
    compares, so the parts are the whole however the weights are set."""
    cov = [[4.0, 2.0, -1.0], [2.0, 3.0, 0.5], [-1.0, 0.5, 1.0]]
    rows = _draw(cov, n=20_000, seed=3)
    for weights in ({"a": 1.0, "b": 1.0, "c": 1.0},
                    {"a": 50.0, "b": 1.0, "c": 0.2},
                    {"a": 0.5, "b": 25.0, "c": 7.0}):
        log = CL.DeltaLog(("a", "b", "c"), epoch=100)
        _feed(log, rows)
        report = log.close(100, weights)
        for stats in (report.all, report.accepted):
            assert sum(stats.influence.values()) == pytest.approx(1.0)
        # A weight of 50 on the largest-variance term takes most of it.
        if weights["a"] == 50.0:
            assert report.all.influence["a"] > 0.9


def test_a_term_pulling_against_the_rest_gets_a_negative_share():
    """Hiding the sign would hide the finding: a share below zero is a score
    whose movement cancels the others' rather than adding to them."""
    cov = np.array([[1.0, -0.95], [-0.95, 1.0]])
    log = CL.DeltaLog(("a", "b"), epoch=100)
    _feed(log, _draw(cov, n=20_000, seed=5))
    report = log.close(100, {"a": 1.0, "b": 0.2})
    shares = report.all.influence
    assert min(shares.values()) < 0.0
    assert sum(shares.values()) == pytest.approx(1.0)


def test_a_flat_decision_gives_no_shares_rather_than_a_division_by_zero():
    """Two terms that cancel exactly: the weighted sum never moves, so there
    is no variance to apportion."""
    rows = np.array([[1.0, -1.0], [-1.0, 1.0], [2.0, -2.0], [-2.0, 2.0]])
    log = CL.DeltaLog(("a", "b"), epoch=10)
    _feed(log, rows)
    report = log.close(10, {"a": 1.0, "b": 1.0})
    assert set(report.all.influence.values()) == {0.0}


# ── A duplicated term ────────────────────────────────────────────────────────

def test_a_duplicated_term_reads_as_one_lever_and_does_not_blow_up():
    """The case the module exists for. Two scores that are the same purchase
    correlate at 1, the effective count drops to the number of real
    directions, and the ridge keeps the inverse finite where the matrix is
    exactly singular."""
    base = _draw([[1.0, 0.0], [0.0, 1.0]], n=5_000, seed=7)
    rows = np.column_stack((base[:, 0], base[:, 0] * 3.0, base[:, 1]))
    log = CL.DeltaLog(("a", "a_twin", "b"), epoch=100)
    _feed(log, rows)
    report = log.close(100, {"a": 1.0, "a_twin": 1.0, "b": 1.0})

    stats = report.all
    assert stats.inactive == ()
    assert stats.r("a", "a_twin") == pytest.approx(1.0, abs=1e-9)
    # Eigenvalues 2, 1, 0: three scores spanning two directions, and the
    # participation ratio sum(eig)^2 / sum(eig^2) = 9 / 5 rather than a
    # count, so a near-duplicate counts as a fraction instead of being
    # thresholded in or out.
    assert stats.effective == pytest.approx(9.0 / 5.0, abs=0.02)
    assert stats.effective < 2.0
    # Not separately identified, and not infinite either.
    assert stats.vif["a"] > 1_000.0
    assert np.isfinite(stats.vif["a"])
    assert stats.vif["b"] == pytest.approx(1.0, abs=0.01)
    assert sum(stats.influence.values()) == pytest.approx(1.0)


# ── A term that does not move ────────────────────────────────────────────────

def test_a_zero_variance_term_is_reported_inactive():
    """A penalty that never moves has no covariance with anything: its row
    would make the matrix singular in a way no ridge should hide, so it is
    left out of the matrix and named instead."""
    base = _draw([[1.0, 0.3], [0.3, 1.0]], n=2_000, seed=11)
    rows = np.column_stack((base[:, 0], np.zeros(len(base)), base[:, 1]))
    log = CL.DeltaLog(("a", "still", "b"), epoch=100)
    _feed(log, rows)
    report = log.close(100, {"a": 1.0, "still": 99.0, "b": 1.0})

    stats = report.all
    assert stats.inactive == ("still",)
    assert stats.terms == ("a", "b")
    assert stats.corr.shape == (2, 2)
    assert "still" not in stats.influence
    assert "still" not in stats.vif
    # Left out of the matrix, still reported: its mean is on the row.
    assert "still" in stats.mean
    assert "still" in report.weights
    assert sum(stats.influence.values()) == pytest.approx(1.0)


def test_everything_still_gives_an_empty_matrix_rather_than_an_error():
    log = CL.DeltaLog(("a", "b"), epoch=10)
    _feed(log, np.zeros((6, 2)))
    report = log.close(10, {"a": 1.0, "b": 1.0})
    assert report.all.terms == ()
    assert report.all.inactive == ("a", "b")
    assert report.all.effective == 0.0
    assert report.all.influence == {}


# ── The terms themselves ─────────────────────────────────────────────────────

def test_the_terms_rebuild_the_total_score_plan_charged():
    """plan_terms is the one derivation of the optimizer's penalties, so its
    weighted terms have to add up to the number score_plan produced."""
    from mosaic.scoring import score_plan

    cfg = ScoreConfig(weight_cut_edges=2.0, weight_pop_deviation=3.0)
    ps = score_plan(np.arange(17), cfg)
    terms = plan_terms(ps, cfg)
    assert sum(t.contribution for t in terms) == pytest.approx(ps.total)
    assert [t.key for t in terms] == ["cut_edges", "pop_deviation"]


def test_only_weighted_terms_are_reported():
    """An unweighted score is skipped by score_plan and leaves a meaningless
    zero behind, so it has no penalty to report."""
    ps = PlanScore(total=10.0, cut_edges=10, partisan_gini=999.0)
    assert [t.key for t in plan_terms(ps, ScoreConfig())] == ["cut_edges"]
    cfg = ScoreConfig(weight_partisan_gini=1.0)
    keys = [t.key for t in plan_terms(ps, cfg)]
    assert keys == ["cut_edges", "partisan_gini"]
    # ... and the order is the fixed one, whichever scores are on.
    assert keys == [k for k in TERM_KEYS if k in set(keys)]


# ── The file on disk ─────────────────────────────────────────────────────────

def test_the_csv_is_one_rectangle_whatever_went_inactive(tmp_path):
    out = tmp_path / "logs" / "x_collinearity.csv"
    writer = CL.EpochCsv(path=out, terms=("a", "still", "b"))
    writer.open()
    base = _draw([[1.0, 0.3], [0.3, 1.0]], n=500, seed=13)
    for epoch in (1, 2):
        log = CL.DeltaLog(("a", "still", "b"), epoch=100)
        rows = np.column_stack(
            (base[:, 0], np.zeros(len(base)) if epoch == 1 else base[:, 1],
             base[:, 1]))
        _feed(log, rows)
        writer.write(log.close(100 * epoch, {"a": 1.0, "still": 2.0, "b": 3.0}))
    writer.close()

    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert float(rows[0]["still_weight"]) == 2.0
    # Inactive in the first epoch, active in the second: empty cells, then
    # numbers, in the same columns.
    assert rows[0]["all_still_vif"] == ""
    assert rows[0]["all_r_a__still"] == ""
    assert float(rows[1]["all_still_vif"]) > 0.0
    assert float(rows[1]["all_r_a__still"]) != 0.0
    assert float(rows[0]["all_r_a__b"]) == pytest.approx(0.3, abs=0.06)


def test_a_writer_that_was_never_opened_is_a_no_op():
    """A run whose log file could not be created carries on without one."""
    log = CL.DeltaLog(("a",), epoch=10)
    _feed(log, np.ones((3, 1)))
    CL.EpochCsv(path="", terms=("a",)).write(log.close(10, {"a": 1.0}))


# ── A real run ───────────────────────────────────────────────────────────────

K = 8
TOL = 0.05
ITERS = 1200
SEED = 1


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


def _arm(runner, score_config, *, iterations=ITERS):
    state = runner.state
    state.reset_run()
    state.update(
        num_districts=K, pop_tolerance=TOL, max_iterations=iterations,
        seed=SEED, score_config=score_config,
        annealing_config=AnnealingConfig(enabled=True),
        tolerance_ratchet_mode="off", tree_mode="compiled",
        county_bias_enabled=False, county_bias=5.0,
        n3_probability=0.0, n3_max_attempts_per_stage=20,
        flip_enabled=False, flip_midpoint=0.835,
        hot_start_assignment=None, hot_start_locked_districts=(),
    )
    return state


def test_a_headless_run_writes_the_log_and_the_series(runner, tmp_path,
                                                      monkeypatch):
    """The whole path: the run observes every valid proposal, closes an epoch
    on the schedule, writes a row and publishes the series the charts read."""
    from mosaic.gui import runner as R

    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    config = ScoreConfig(weight_holistic_compactness=50.0,
                         weight_holistic_splitting=25.0,
                         weight_pop_deviation=1.0)
    state = _arm(runner, config)
    runner.run_algorithm()
    assert state.status is AlgorithmStatus.COMPLETED, state.error_message

    logs = sorted((tmp_path / "output" / "run_logs").glob("*_collinearity.csv"))
    assert len(logs) == 1, "the run wrote no collinearity log"
    with logs[0].open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Epochs of 500 over 1,200 iterations: two full ones and the tail.
    assert R.epoch_length(ITERS) == 500
    assert len(rows) == 3
    assert [int(r["iteration"]) for r in rows] == [500, 1000, 1200]
    assert all(int(r["n_proposals"]) > 0 for r in rows)
    assert all(int(r["n_recom2"]) > 0 and int(r["n_flip"]) == 0 for r in rows)

    terms = ("cut_edges", "holistic_compactness", "holistic_splitting",
             "pop_deviation")
    for row in rows:
        shares = [float(row[f"all_{t}_influence"]) for t in terms]
        assert sum(shares) == pytest.approx(1.0, abs=1e-4)
        assert 1.0 <= float(row["all_effective_objectives"]) <= len(terms)
        for t in terms:
            assert float(row[f"{t}_weight"]) > 0.0
    # Compactness and County Congruence are the pair this log exists to find.
    # Column names follow the fixed term order, so the pair is spelled in
    # that order whichever way round the scores were switched on.
    assert float(rows[0]["all_r_holistic_splitting__holistic_compactness"]) != 0.0

    # The state carries the newest epoch, and the history carries the series.
    report = state.collinearity
    assert report is not None and report.iteration == 1200
    iters, values = state.history.columns(
        (EFFECTIVE_OBJECTIVES, influence_series("holistic_compactness")))
    for name, series in values.items():
        drawn = series[~np.isnan(series)]
        assert len(drawn), f"{name} was never recorded"
    # The series is a step per epoch, and the last step is the last epoch the
    # loop was still running to publish: the final one closes after the last
    # iteration, so it reaches the state and the file but not the chart.
    assert float(values[EFFECTIVE_OBJECTIVES][-1]) == pytest.approx(
        float(rows[1]["all_effective_objectives"]), rel=1e-5)
    steps = set(np.round(values[EFFECTIVE_OBJECTIVES][
        ~np.isnan(values[EFFECTIVE_OBJECTIVES])], 5))
    assert len(steps) == 2


def test_a_reweight_closes_the_epoch_early(runner, tmp_path, monkeypatch):
    """The covariance was gathered under the old weights, so an epoch may not
    straddle a weight change."""
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path))
    state = _arm(runner, ScoreConfig(weight_holistic_compactness=50.0),
                 iterations=4000)
    thread = threading.Thread(target=runner.run_algorithm, daemon=True,
                              name="algo-collinearity")
    thread.start()
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        if state.status is AlgorithmStatus.RUNNING \
                and state.current_iteration > 20:
            break
        time.sleep(0.01)
    assert state.current_iteration > 20, state.error_message
    state.request_reweight(ScoreConfig(weight_holistic_compactness=50.0,
                                       weight_pop_deviation=10.0))
    while time.monotonic() < deadline:
        if state.reweight_count == 1:
            break
        time.sleep(0.01)
    assert state.reweight_count == 1
    state.request_stop()
    thread.join(timeout=120.0)
    assert not thread.is_alive()
    assert state.status is not AlgorithmStatus.ERROR, state.error_message

    # The reweight switched a score on, so the term list changed and the log
    # continues in a second file with the new header.
    logs = sorted((tmp_path / "output" / "run_logs").glob("*_collinearity.csv"))
    assert len(logs) == 2
    with logs[1].open(newline="", encoding="utf-8") as f:
        assert "pop_deviation_weight" in next(csv.reader(f))
    with logs[0].open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # The first row ends well before the epoch length, at the reweight, and
    # the next epoch starts there rather than at a multiple of 500.
    assert rows, "the reweight closed no epoch"
    first = int(rows[0]["iteration"])
    assert 0 < first < 500
    assert first in state.history.marks()
    if len(rows) > 1:
        assert int(rows[1]["epoch_start"]) == first


# ── On screen ────────────────────────────────────────────────────────────────

def _epoch(terms, weights, cov, *, n=800, seed=0, iteration=500):
    """One closed epoch over a known covariance, for the cards to draw."""
    log = CL.DeltaLog(terms, epoch=100)
    rows = np.random.default_rng(seed).multivariate_normal(
        np.zeros(len(terms)), np.asarray(cov), size=n)
    _feed(log, rows, accept=lambda i: i % 3 == 0)
    return log.close(iteration, weights)


def test_the_card_draws_the_latest_epoch(app):
    """"How the goals move together": the heatmap resizes to the epoch's
    active terms and the line says how many directions are left."""
    import dearpygui.dearpygui as dpg

    terms = ("cut_edges", "holistic_compactness", "pop_deviation")
    report = _epoch(terms, {"cut_edges": 1.0, "holistic_compactness": 50.0,
                            "pop_deviation": 1.0},
                    [[1.0, 0.6, 0.0], [0.6, 1.0, 0.0], [0.0, 0.0, 1.0]])
    app.state.collinearity = report
    app._set_visual("collinearity", True)
    try:
        for _ in range(3):
            app.run_frame()
        assert dpg.is_item_shown("panel_collinearity")
        heat = dpg.get_item_configuration(app._collin_heat)
        assert heat["rows"] == heat["cols"] == len(terms)
        assert heat["scale_min"] == -1.0 and heat["scale_max"] == 1.0
        note = dpg.get_value(app._collin_note)
        assert f"out of {len(terms)}" in note and "independent goals" in note
        # The scale is a brown-to-teal diverging ramp: neither end reads as a
        # party on a map of redistricting goals.
        assert dpg.does_item_exist(app._collin_map)
    finally:
        app._set_visual("collinearity", False)
        app.state.collinearity = None
        app.run_frame()


def test_the_contributors_panel_shows_influence_beside_level(app):
    """The second bar, and the column beside the share it is drawn against."""
    import dearpygui.dearpygui as dpg

    terms = ("holistic_compactness", "pop_deviation")
    report = _epoch(terms, {"holistic_compactness": 50.0,
                            "pop_deviation": 1.0},
                    [[1.0, 0.0], [0.0, 1.0]])
    app.state.collinearity = report
    app.state.score_breakdown = {"Compactness": 900.0,
                                 "Population Deviation": 100.0}
    app._set_visual("contrib", True)
    try:
        app._contrib_sig = None
        for _ in range(3):
            app.run_frame()
        rows = [[dpg.get_value(c) for c in cells]
                for tr, cells in app._contrib_table_rows
                if dpg.is_item_shown(tr)]
        assert rows, "the contributors table drew nothing"
        assert all(len(r) == 4 for r in rows)
        titled = {r[0]: r for r in rows}
        compact = titled["Compact districts"]
        assert compact[2] == "90.0%"                   # share of the total
        assert compact[3].endswith("%") and compact[3] != "--"
        # The two readings disagree, which is the point of drawing both: the
        # deviation penalty is a tenth of the total and half the decision.
        assert compact[2] != compact[3]
        shown = [s for s in app._contrib_infl_goal_series
                 if dpg.is_item_shown(s)]
        assert len(shown) == len(rows)
    finally:
        app._set_visual("contrib", False)
        app.state.collinearity = None
        app.state.score_breakdown = {}
        app._contrib_sig = None
        app.run_frame()
