"""The probability penalties stay real.

Chance of Majority and the Hinge charge a probability as its shortfall,
``(1 - p) ** 1.5 * 100``. The probability comes out of a 17-node Gauss-Hermite
quadrature whose weights do not sum to exactly sqrt(2*pi) in floating point, so
an outcome that is certain at every swing node integrates to
1.0000000000000002. ``(1 - p)`` is then -2.2e-16, its 1.5th power is a complex
number, and the next comparison of totals raised

    TypeError: '>' not supported between instances of 'complex' and 'float'

in the search thread, which killed it. That is what happened on a 150-district
run whose hinge target one party was certain to clear.

Whether a certain outcome lands a hair above 1 or a hair below depends on the
last bits of the per-node seat-count sums, so these use real votes where the
rounding is known to go each way: the bundled North Carolina sample's precincts
ranked by Democratic share and dealt into 150 districts. On that plan the
default 3% swing lands just under 1, a 0.5% swing (the slider's minimum) lands
past it, and a 1% swing lands on exactly 1.
"""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from mosaic.scoring import score_plan
from mosaic.scoring.partisan import (
    _GH_NORM,
    _GH_WEIGHTS,
    _clamp_prob,
    _poisson_binomial_ge_batched,
    build_p_wins_matrix,
    district_dem_shares,
    k_to_sigma,
    score_hinge_chance,
    score_majority_chance,
    shortfall_penalty,
)
from mosaic.scoring.score import PlanScore, ScoreConfig
from mosaic.scoring.terms import plan_terms

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"

K = 150
PAST_ONE = 0.005      # swing at which a certain hinge integrates past 1
EXACTLY_ONE = 0.01    # ... and at which it integrates to exactly 1


def _old_shortfall(p: float):
    """The expression the four sites used before, kept to compare against."""
    return (1.0 - p) ** 1.5 * 100.0


@pytest.fixture(scope="module")
def plan():
    """(dem votes, gop votes, a 150-district assignment) on the real sample.

    Precincts ranked by Democratic share and dealt into 150 equal runs: the
    most Democratic districts are near-unanimous, so "Democrats win at least
    one" is certain, and the least Democratic ones make the Republican mirror
    certain too. Scoring the partisan terms needs neither population balance
    nor contiguity, so the sample's 2,666 precincts -- too coarse to partition
    into 150 balanced districts -- still give a real 150-district vote set.
    """
    gpd = pytest.importorskip("geopandas")
    from mosaic.io.inspect import inspect_shapefile

    inspection = inspect_shapefile(str(SHAPEFILE))
    table = gpd.read_file(SHAPEFILE, ignore_geometry=True)
    dem_col, gop_col = inspection.hint_election
    dem = table[dem_col].to_numpy(dtype=np.float64)
    gop = table[gop_col].to_numpy(dtype=np.float64)
    order = np.argsort(dem / np.maximum(dem + gop, 1.0))
    assignment = np.empty(len(dem), dtype=np.int32)
    assignment[order] = np.arange(len(dem)) * K // len(dem)
    assert len(np.unique(assignment)) == K
    return dem, gop, assignment


def _raw_hinge(plan, swing: float, dem_threshold: int) -> float:
    """The probability as the quadrature produces it, before any clamp."""
    dem, gop, assignment = plan
    shares, _ = district_dem_shares(assignment, dem, gop, K)
    p_wins = build_p_wins_matrix(shares, k_to_sigma(0.9), swing)
    per_node = _poisson_binomial_ge_batched(p_wins, dem_threshold)
    return float(np.dot(_GH_WEIGHTS, per_node)) / _GH_NORM


def _score(plan, **config) -> PlanScore:
    dem, gop, assignment = plan
    cfg = ScoreConfig(**config)
    return score_plan(np.arange(16, dtype=np.int32), cfg, assignment=assignment,
                      dem_votes=dem, gop_votes=gop, n_districts=K), cfg


def _assert_real_finite(ps: PlanScore, cfg: ScoreConfig) -> None:
    """Every number the plan score holds, and every penalty the optimizer
    charged, is a real, finite float -- not complex, not NaN, not infinite."""
    for f in fields(ps):
        value = getattr(ps, f.name)
        assert not isinstance(value, complex), f"{f.name} is complex: {value!r}"
        assert isinstance(value, (int, float)), f"{f.name} is {type(value)}"
        assert math.isfinite(value), f"{f.name} is {value!r}"
    terms = plan_terms(ps, cfg)
    assert terms, "no term was weighted"
    for term in terms:
        assert isinstance(term.penalty, float), (term.key, term.penalty)
        assert math.isfinite(term.penalty), (term.key, term.penalty)
        assert 0.0 <= term.penalty <= 100.0, (term.key, term.penalty)
    assert isinstance(ps.total, float) and math.isfinite(ps.total)
    # The comparison that crashed the search thread.
    assert (ps.total > ps.total - 1.0) is True


# ── The plan that crashed ────────────────────────────────────────────────────

def test_this_plan_really_integrates_past_one(plan):
    """The regression test below is only worth anything while its plan still
    reproduces the bug: a certain hinge whose raw probability rounds past 1.
    If a change to the quadrature moves it, this fails first and says so."""
    raw = _raw_hinge(plan, PAST_ONE, dem_threshold=1)
    assert raw > 1.0, f"raw probability {raw!r} no longer exceeds 1"
    old = _old_shortfall(raw)
    assert isinstance(old, complex), "the old expression no longer goes complex"


def test_a_certain_hinge_scores_as_real_finite_floats(plan):
    """Every score this vote set supports switched on at once, with the
    Democratic hinge target one district -- certain on this plan."""
    ps, cfg = _score(
        plan, election_swing_sigma=PAST_ONE,
        weight_cut_edges=1.0, weight_hinge=1.0, hinge_threshold=1,
        hinge_dem=True, weight_majority_chance_dem=1.0,
        weight_mean_median=1.0, weight_efficiency_gap=1.0,
        weight_partisan_bias=1.0, weight_partisan_gini=1.0,
        weight_dem_seats=1.0, weight_holistic_proportionality=1.0,
        weight_holistic_competitiveness=1.0)
    _assert_real_finite(ps, cfg)
    # Certain, and charged nothing for it.
    assert ps.hinge_chance == 1.0
    hinge = next(t for t in plan_terms(ps, cfg) if t.key == "hinge")
    assert hinge.penalty == 0.0


@pytest.mark.parametrize("threshold", [1, 2, 10, 25, 46])
def test_every_certain_threshold_scores_real(plan, threshold):
    assert _raw_hinge(plan, PAST_ONE, threshold) > 1.0
    ps, cfg = _score(plan, election_swing_sigma=PAST_ONE, weight_cut_edges=0.0,
                     weight_hinge=1.0, hinge_threshold=threshold,
                     hinge_dem=True)
    _assert_real_finite(ps, cfg)
    assert ps.hinge_chance == 1.0
    assert ps.total == 0.0


def test_the_republican_hinge_never_shows_a_negative_probability(plan):
    """The mirror image never went complex -- its base works out to p itself
    -- but it displayed the probability as -2.2e-16 and charged
    100.00000000000004. A Republican target of 149 is the Democratic
    threshold 2, certain on this plan, so Republicans are certain to miss."""
    assert _raw_hinge(plan, PAST_ONE, dem_threshold=2) > 1.0
    ps, cfg = _score(plan, election_swing_sigma=PAST_ONE, weight_cut_edges=0.0,
                     weight_hinge=1.0, hinge_threshold=149, hinge_dem=False)
    _assert_real_finite(ps, cfg)
    assert ps.hinge_chance == 0.0
    assert ps.total == 100.0


# ── Exactly one, and everything in range, scores as before ───────────────────

def test_a_probability_of_exactly_one_scores_as_before(plan):
    raw = _raw_hinge(plan, EXACTLY_ONE, dem_threshold=1)
    assert raw == 1.0, f"this plan now integrates to {raw!r}, not exactly 1"
    ps, cfg = _score(plan, election_swing_sigma=EXACTLY_ONE,
                     weight_cut_edges=0.0, weight_hinge=1.0, hinge_threshold=1,
                     hinge_dem=True)
    _assert_real_finite(ps, cfg)
    assert ps.hinge_chance == 1.0
    assert ps.total == _old_shortfall(1.0) == 0.0


@pytest.mark.parametrize("swing", [EXACTLY_ONE, 0.03])
def test_in_range_probabilities_score_bit_for_bit_as_before(plan, swing):
    """The clamps are the identity on [0, 1], so every plan whose probability
    was in range is charged exactly what it was -- the same bits, not merely
    close. Checked at every hinge threshold on two swings, and for both
    majority probabilities."""
    dem, gop, assignment = plan
    shares, _ = district_dem_shares(assignment, dem, gop, K)
    sigma_d = k_to_sigma(0.9)
    p_wins = build_p_wins_matrix(shares, sigma_d, swing)
    for threshold in range(1, K + 1):
        raw = _raw_hinge(plan, swing, threshold)
        assert 0.0 <= raw <= 1.0
        p = score_hinge_chance(None, None, None, K, dem_threshold=threshold,
                               _shares=shares, _sigma_d=sigma_d,
                               _p_wins=p_wins)
        assert p == raw
        assert shortfall_penalty(p) == _old_shortfall(raw)
    p_dem, p_rep, pen_dem, pen_rep = score_majority_chance(
        None, None, None, K, _shares=shares, _sigma_d=sigma_d, _p_wins=p_wins)
    assert pen_dem == _old_shortfall(p_dem)
    assert pen_rep == _old_shortfall(p_rep)


def test_the_clamps_are_the_identity_on_the_unit_interval():
    for p in np.concatenate([np.linspace(0.0, 1.0, 1001),
                             [0.0, 1.0, np.nextafter(1.0, 0.0),
                              np.nextafter(0.0, 1.0)]]):
        p = float(p)
        assert _clamp_prob(p) == p
        assert shortfall_penalty(p) == _old_shortfall(p)


def test_out_of_range_probabilities_are_clamped_and_charged_real():
    over = 1.0000000000000002
    under = -2.220446049250313e-16
    assert _clamp_prob(over) == 1.0
    assert _clamp_prob(under) == 0.0
    assert shortfall_penalty(over) == 0.0
    assert isinstance(shortfall_penalty(over), float)
    assert shortfall_penalty(under) == pytest.approx(100.0)
    assert isinstance(_old_shortfall(over), complex)      # what it replaced


def test_a_nan_probability_stays_nan_rather_than_scoring_perfectly():
    """Python's max(0.0, nan) is 0.0, which would report a broken calculation
    as a certain one. The clamps keep NaN visible."""
    assert math.isnan(_clamp_prob(float("nan")))
    assert math.isnan(shortfall_penalty(float("nan")))


# ── Majority, at the producer ────────────────────────────────────────────────

def test_a_certain_majority_is_clamped_where_it_is_produced():
    """Every district certain at every swing node: each node's seat-count sum
    is exactly 1, and the quadrature carries it past 1. Even districts take
    the tie path, whose complement used to go negative."""
    certain = np.ones((len(_GH_WEIGHTS), K))
    raw = float(np.dot(_GH_WEIGHTS, np.ones(len(_GH_WEIGHTS)))) / _GH_NORM
    assert raw > 1.0                                      # the bug's premise
    p_dem, p_rep, pen_dem, pen_rep = score_majority_chance(
        None, None, None, K, _shares=np.full(K, 0.9), _sigma_d=0.04,
        _p_wins=certain)
    assert (p_dem, p_rep) == (1.0, 0.0)
    assert (pen_dem, pen_rep) == (0.0, 100.0)
    for value in (p_dem, p_rep, pen_dem, pen_rep):
        assert isinstance(value, float) and math.isfinite(value)
    # Odd districts take the other branch, p_rep = 1 - p_dem.
    p_dem, p_rep, pen_dem, pen_rep = score_majority_chance(
        None, None, None, K - 1, _shares=np.full(K - 1, 0.9), _sigma_d=0.04,
        _p_wins=certain[:, : K - 1])
    assert (p_dem, p_rep, pen_dem, pen_rep) == (1.0, 0.0, 0.0, 100.0)


def test_the_hinge_is_clamped_where_it_is_produced():
    certain = np.ones((len(_GH_WEIGHTS), K))
    p = score_hinge_chance(None, None, None, K, dem_threshold=1,
                           _shares=np.full(K, 0.9), _sigma_d=0.04,
                           _p_wins=certain)
    assert p == 1.0 and isinstance(p, float)


# ── The other fractional powers ──────────────────────────────────────────────
# Checked for the same negative-base risk and found guarded; pinned here at
# their edges so a change that removes a guard fails a test.

def test_competitiveness_stays_real_at_its_edges():
    from mosaic.scoring.holistic_competitiveness import (
        holistic_competitiveness_from_shares,
    )

    for shares in (np.full(K, 0.5), np.full(K, 0.999), np.full(K, 0.001),
                   np.linspace(0.0, 1.0, K)):
        for p_district in (None, np.full(K, 0.5), np.ones(K), np.zeros(K)):
            cdf, pen = holistic_competitiveness_from_shares(
                shares, 0.04, unclipped=True, _p_district=p_district)
            assert isinstance(pen, float) and math.isfinite(pen)
            assert 0.0 <= pen <= 100.0


def test_compactness_stays_real_at_its_edges():
    from mosaic.scoring.holistic_compactness import _band_penalty

    for raw in (-1.0, 0.0, 0.1, 0.3, 0.5, 0.6, 0.64999999, 0.65, 0.7, 1.0, 2.0):
        for lo, hi in ((0.25, 0.50), (0.10, 0.50)):
            pen = _band_penalty(raw, lo, hi, unclipped=True)
            assert isinstance(pen, float) and math.isfinite(pen), (raw, pen)
            assert 0.0 <= pen <= 100.0


def test_the_ratio_rescales_stay_real_at_their_edges():
    from mosaic.scoring import community_congruence as CC
    from mosaic.scoring import minority_cohesion as MC

    for module in (CC, MC):
        for k in (1, 2, 14, K):
            r5, rs, r95 = module._band(k)
            for r in (-1.0, 0.0, 1e-12, r5 / 2, r5, rs, r95, 2 * r95):
                pen = module._rescale_ratio(r, r5, rs, r95)
                assert isinstance(pen, float) and math.isfinite(pen), (r, pen)
                assert 0.0 <= pen <= 100.0
