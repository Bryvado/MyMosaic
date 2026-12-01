"""Partisan scoring metrics for redistricting plans.

Mean-Median, Efficiency Gap, and Partisan Bias return a raw signed statistic
plus a configurable fair/D/Republican penalty. The normalized penalty is linear
by default and quadratic when ``quadratic_penalty`` is enabled. Expected
Democratic Seats uses a linear directional penalty. Majority and hinge targets
use ``(1 - probability) ** 1.5 * 100``.

Probabilistic metrics use district win probabilities derived from a Gaussian
model. Majority and hinge probabilities integrate a Poisson-binomial seat-count
distribution over 17 Gauss-Hermite swing nodes. Robust Efficiency Gap uses a
closed-form expectation with its module-level statewide swing sigma.

The quadrature can land a probability a rounding error outside [0, 1]: the 17
weights do not sum to exactly sqrt(2*pi) in floating point, so an outcome that
is certain at every swing node integrates to 1.0000000000000002. ``(1 - p) **
1.5`` of that is a complex number, and a complex total cannot be compared with
a real one -- which is how a 150-district run whose hinge target was certain
killed its search thread. So every probability is clamped to [0, 1] where it
is produced (``_clamp_prob``), and every shortfall base at zero before the
fractional power (``shortfall_penalty``). Both are the identity on [0, 1], so a
plan whose probability is in range -- including exactly 1 -- scores exactly as
it did.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Numba JIT for the Poisson Binomial DP inner loop.
from numba import njit
from scipy.special import ndtr, ndtri


@njit(cache=True)
def _nb_pb_ge_batched(p_wins, threshold):
    """JIT Poisson Binomial P(sum >= threshold) for M scenarios × n districts."""
    M = p_wins.shape[0]
    n = p_wins.shape[1]
    dp = np.zeros((M, n + 1))
    for i in range(M):
        dp[i, 0] = 1.0
    for j in range(n):
        for i in range(M):
            p = p_wins[i, j]
            q = 1.0 - p
            for k in range(n, 0, -1):
                dp[i, k] = dp[i, k] * q + dp[i, k - 1] * p
            dp[i, 0] *= q
    result = np.zeros(M)
    for i in range(M):
        s = 0.0
        for k in range(threshold, n + 1):
            s += dp[i, k]
        result[i] = s
    return result

@njit(cache=True)
def _nb_inversion_terms(p_wins, threshold, dem_lost, rep_lost):
    """Same two majority DPs and per-node blend, in one compiled call."""
    dem = _nb_pb_ge_batched(p_wins, threshold)
    rep = _nb_pb_ge_batched(1.0 - p_wins, threshold)
    return dem_lost * dem + rep_lost * rep


def _clamp_prob(p: float) -> float:
    """A probability clamped to [0, 1].

    Written out rather than as ``min(1.0, max(0.0, p))`` so that a NaN stays
    NaN: Python's ``max(0.0, nan)`` is 0.0, which would report a broken
    calculation as a certain one.
    """
    if p > 1.0:
        return 1.0
    if p < 0.0:
        return 0.0
    return p


def shortfall_penalty(p: float) -> float:
    """A probability charged as its shortfall: ``(1 - p) ** 1.5 * 100``.

    The base is clamped at zero, so a ``p`` that rounding has carried just
    past 1 costs nothing rather than a complex number. ``max(1.0 - p, 0.0)``,
    in that order, for the same reason as ``_clamp_prob``: a NaN base stays
    NaN rather than becoming a perfect score. On [0, 1] this is exactly the
    expression it replaces.
    """
    return max(1.0 - p, 0.0) ** 1.5 * 100.0


# Shared swing uncertainty (partisan-environment sigma).
# Default 0.03 (3pp). User-configurable via ScoreConfig.election_swing_sigma.
_EG_SWING_SIGMA: float = 0.03

# Gauss-Hermite quadrature constants for CoM swing integration (probabilists' convention).
# hermegauss integrates against exp(-x^2/2); divide by sqrt(2*pi) to integrate against N(0,1).
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(17)
_GH_NORM: float = float(np.sqrt(2.0 * np.pi))


@njit(cache=True)
def _district_dem_shares(assignment, dem_votes, gop_votes, n_districts):
    """Accumulate both parties in precinct order without full-precinct copies."""
    if len(dem_votes) != len(assignment) or len(gop_votes) != len(assignment):
        raise ValueError("The weights and list don't have the same length.")
    size = max(n_districts, 0)
    for district in assignment:
        if district < 0:
            raise ValueError("'list' argument must have no negative elements")
        size = max(size, district + 1)
    dem_d = np.zeros(size, dtype=np.float64)
    gop_d = np.zeros(size, dtype=np.float64)
    for i in range(len(assignment)):
        district = assignment[i]
        dem_d[district] += np.float64(dem_votes[i])
        gop_d[district] += np.float64(gop_votes[i])
    total_d = dem_d + gop_d
    shares = np.full(size, 0.5)
    for district in range(size):
        if total_d[district] > 0:
            shares[district] = dem_d[district] / total_d[district]
    return shares, total_d


def district_dem_shares(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aggregate votes to district level.

    Returns:
        shares  -- (n_districts,) float D two-party share
        total_d -- (n_districts,) float total two-party votes per district
    """
    if n_districts < 0:
        raise ValueError("'minlength' must not be negative")
    return _district_dem_shares(assignment, dem_votes, gop_votes, n_districts)


def _eg_votes(shares: np.ndarray, total_d: np.ndarray,
              total_votes: float | None = None) -> float:
    """
    Vote-weighted efficiency gap.

    EG = (total_wasted_dem - total_wasted_rep) / total_votes
    """
    if total_votes is None:
        total_votes = float(total_d.sum())
    if total_votes == 0.0:
        return 0.0
    dem_wins = shares > 0.5
    wasted_dem = np.where(dem_wins, (shares - 0.5) * total_d, shares * total_d)
    wasted_rep = np.where(dem_wins,
                          (1.0 - shares) * total_d,
                          (0.5 - shares) * total_d)
    return float((wasted_dem.sum() - wasted_rep.sum()) / total_votes)


@lru_cache(maxsize=32)
def k_to_sigma(win_prob_at_55: float) -> float:
    """Per-district Gaussian sigma from the P(win | share=0.55) calibration point."""
    p = float(np.clip(win_prob_at_55, 0.501, 0.9999))
    return 0.05 / ndtri(p)


def p_win_gaussian(share: np.ndarray, sigma: float) -> np.ndarray:
    """P(D wins district) = Phi((share - 0.5) / sigma). Vectorized over districts."""
    return ndtr((share - 0.5) * (1.0 / sigma))


def _eg_votes_robust(shares: np.ndarray, total_d: np.ndarray,
                     sigma: float, *, p_dem_wins: np.ndarray | None = None,
                     total_votes: float | None = None) -> float:
    """
    Expected vote-weighted EG when each district's share is N(share, sigma^2).

    Closed-form via the normal CDF -- no sampling, no RNG, fully deterministic.
    Falls back to _eg_votes when sigma <= 0.
    """
    if total_votes is None:
        total_votes = float(total_d.sum())
    if total_votes == 0.0:
        return 0.0
    if sigma <= 0.0:
        return _eg_votes(shares, total_d, total_votes)
    if p_dem_wins is None:
        p_dem_wins = ndtr((shares - 0.5) / sigma)
    contrib = total_d * ((2.0 * shares - 0.5) - p_dem_wins)
    return float(contrib.sum() / total_votes)


def eg_from_shares(shares: np.ndarray, total_d: np.ndarray) -> float:
    """Vote-weighted efficiency gap. Public alias for _eg_votes."""
    return _eg_votes(shares, total_d)


def party_display_scores(shares, total_d, sigma_comb, sigma_d, vote_share,
                         total_votes, robust, favor_dem, p_dem_wins=None):
    """Batch the four unweighted live displays; retain the seats penalty field.

    Uses the public scorers' array arithmetic, including expected seats'
    reciprocal multiplication rather than reusing division-based probabilities.
    Call only for nonempty float64 shares with all four objective weights zero.
    """
    n = len(shares)
    ordered = np.sort(shares)
    median = (0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
              if n % 2 == 0 else float(ordered[n // 2]))
    mm = float(shares.sum() / n - median)
    if robust:
        eg_sigma = float(np.sqrt(_EG_SWING_SIGMA ** 2 + sigma_d ** 2))
        eg = _eg_votes_robust(shares, total_d, eg_sigma,
                             p_dem_wins=p_dem_wins, total_votes=total_votes)
    else:
        eg = _eg_votes(shares, total_d, total_votes)
    seats = float(p_win_gaussian(shares, sigma_comb).sum())
    seats_penalty = max(0.0, min(100.0,
        (n - seats if favor_dem else seats) / n * 100.0))
    bias = 0.5 - float(ndtr((shares + (0.5 - vote_share) - 0.5) / sigma_comb).sum() / n)
    return (mm, 0.0), (eg, 0.0), (seats, seats_penalty), (bias, 0.0)


def score_mean_median(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
    mode: str = "fair",          # "fair" | "favor_dem" | "favor_rep"
    bound: float = 0.20,
    quadratic_penalty: bool = False,
    _shares: np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Unified Mean-Median score (one row, three modes).

    Returns:
        raw     -- actual mean-median value (for display).
        penalty -- in [0, 100].

    Each mode computes a normalized value d in [0, 1]:
        fair       -- d = min(1, abs(raw) / bound)
        favor_dem  -- d = clamp01((raw + bound) / (2 * bound))    # raw=-bound -> 0
        favor_rep  -- d = clamp01((bound - raw) / (2 * bound))    # raw=+bound -> 0
    Penalty = (d^2 if quadratic_penalty else d) * 100.
    """
    if _shares is None:
        _shares, _ = district_dem_shares(assignment, dem_votes, gop_votes, n_districts)
    _s = np.sort(_shares)
    n = len(_s)
    _med = 0.5 * (_s[n // 2 - 1] + _s[n // 2]) if n % 2 == 0 else float(_s[n // 2])
    raw = float(_shares.mean() - _med)

    if mode == "favor_dem":
        d = max(0.0, min(1.0, (raw + bound) / (2.0 * bound)))
    elif mode == "favor_rep":
        d = max(0.0, min(1.0, (bound - raw) / (2.0 * bound)))
    else:  # "fair"
        d = min(1.0, abs(raw) / bound)
    penalty = (d * d if quadratic_penalty else d) * 100.0
    return raw, penalty


def score_efficiency_gap(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
    mode: str = "fair",          # "fair" | "favor_dem" | "favor_rep"
    bound: float = 0.35,
    quadratic_penalty: bool = False,
    robust: bool = True,
    win_prob_at_55: float = 0.9,
    _shares: np.ndarray | None = None,
    _total_d: np.ndarray | None = None,
    _sigma_d: float | None = None,
    _p_dem_wins: np.ndarray | None = None,
    _total_votes: float | None = None,
) -> tuple[float, float]:
    """
    Unified Efficiency Gap score (one row, three modes).

    Robust (default): integrates out both partisan-environment uncertainty
      (sigma_swing = _EG_SWING_SIGMA = 3pp) and per-district electoral noise
      (sigma_district from win_prob_at_55) via sigma_combined.
    Static: vote-weighted EG at the current partisan split, no noise.

    Modes match score_mean_median's d-then-optional-square pattern.
    """
    if _shares is None or _total_d is None:
        _shares, _total_d = district_dem_shares(assignment, dem_votes, gop_votes, n_districts)

    if robust:
        if _sigma_d is None:
            _sigma_d = k_to_sigma(win_prob_at_55)
        sigma_comb = float(np.sqrt(_EG_SWING_SIGMA ** 2 + _sigma_d ** 2))
        raw = _eg_votes_robust(_shares, _total_d, sigma_comb,
                              p_dem_wins=_p_dem_wins, total_votes=_total_votes)
    else:
        raw = _eg_votes(_shares, _total_d, _total_votes)

    if mode == "favor_dem":
        d = max(0.0, min(1.0, (raw + bound) / (2.0 * bound)))
    elif mode == "favor_rep":
        d = max(0.0, min(1.0, (bound - raw) / (2.0 * bound)))
    else:  # "fair"
        d = min(1.0, abs(raw) / bound)
    penalty = (d * d if quadratic_penalty else d) * 100.0
    return raw, penalty


def score_dem_seats(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
    favor_dem: bool = True,
    win_prob_at_55: float = 0.9,
    swing_sigma: float = _EG_SWING_SIGMA,
    _shares: np.ndarray | None = None,
    _sigma_d: float | None = None,
    _sigma_comb: float | None = None,
) -> tuple[float, float]:
    """
    Expected Dem seats as a directional penalty (no target).

    Returns:
        raw     -- expected number of Dem seats (for display)
        penalty -- linear [0, 100]. 0 = the toggled-for party already wins
                   every seat; 100 = the opposite extreme.

    favor_dem=True pushes the plan toward more Dem seats (penalty = (n - raw)/n * 100).
    favor_dem=False pushes toward more GOP seats (penalty = raw/n * 100).
    """
    if _sigma_comb is None:
        if _sigma_d is None:
            _sigma_d = k_to_sigma(win_prob_at_55)
        _sigma_comb = float(np.sqrt(swing_sigma ** 2 + _sigma_d ** 2))
    if _shares is None:
        _shares, _ = district_dem_shares(assignment, dem_votes, gop_votes, n_districts)
    raw = float(p_win_gaussian(_shares, _sigma_comb).sum())
    if n_districts <= 0:
        return raw, 0.0
    if favor_dem:
        penalty = max(0.0, min(100.0, (n_districts - raw) / n_districts * 100.0))
    else:
        penalty = max(0.0, min(100.0, raw / n_districts * 100.0))
    return raw, penalty


def _poisson_binomial_ge_batched(p_wins_matrix: np.ndarray, threshold: int) -> np.ndarray:
    """
    Vectorized P(sum >= threshold) for M independent-Bernoulli scenarios at once.

    p_wins_matrix: (M, n) — row k is the win-prob vector for scenario k.
    Returns: (M,) float array.
    """
    return _nb_pb_ge_batched(p_wins_matrix, threshold)


@lru_cache(maxsize=32)
def _swing_node_offsets(sigma_d: float, swing_sigma: float) -> np.ndarray:
    """Run-constant quadrature offsets; never expose a writable cached array."""
    offsets = _GH_NODES * swing_sigma * (1.0 / sigma_d)
    offsets.setflags(write=False)
    return offsets


def build_p_wins_matrix(
    shares: np.ndarray, sigma_d: float, swing_sigma: float,
) -> np.ndarray:
    """(M, n) Gauss-Hermite win-prob matrix used by both the majority-chance
    and hinge scorers. Identical inputs -> identical matrix, so score_plan
    builds it once per iteration and shares it across both scorers."""
    inv_sigma_d = 1.0 / sigma_d
    centered = (shares - 0.5) * inv_sigma_d
    node_offsets = _swing_node_offsets(sigma_d, swing_sigma)   # (M,)
    return ndtr(centered[None, :] + node_offsets[:, None])  # (M, n)


def score_hinge_chance(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
    dem_threshold: int,
    win_prob_at_55: float = 0.9,
    swing_sigma: float = _EG_SWING_SIGMA,
    _shares: np.ndarray | None = None,
    _sigma_d: float | None = None,
    _p_wins: np.ndarray | None = None,
) -> float:
    """
    P(D wins >= dem_threshold districts), integrated over the shared swing.

    Always expressed from the D perspective; callers convert for R targets via
    P(R wins >= k) = P(D wins >= n - k + 1) → pass dem_threshold = n - k + 1.

    _shares / _sigma_d: pre-computed values from score_plan to avoid redundant work.
    _p_wins: pre-built (M, n) win-prob matrix shared with score_majority_chance.
    Returns the probability, clamped to [0, 1]: the quadrature can carry a
    certain outcome to 1.0000000000000002 (see the module docstring).
    """
    if _sigma_d is None:
        _sigma_d = k_to_sigma(win_prob_at_55)
    if _shares is None:
        _shares, _ = district_dem_shares(assignment, dem_votes, gop_votes, n_districts)

    if _p_wins is None:
        _p_wins = build_p_wins_matrix(_shares, _sigma_d, swing_sigma)
    p_per_node = _poisson_binomial_ge_batched(_p_wins, dem_threshold)  # (M,)
    return _clamp_prob(float(np.dot(_GH_WEIGHTS, p_per_node)) / _GH_NORM)


def score_majority_chance(
    assignment: np.ndarray,
    dem_votes: np.ndarray,
    gop_votes: np.ndarray,
    n_districts: int,
    win_prob_at_55: float = 0.9,
    swing_sigma: float = _EG_SWING_SIGMA,
    _shares: np.ndarray | None = None,
    _sigma_d: float | None = None,
    _p_wins: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """
    Probability each party wins a majority of districts, integrated over the shared swing.

    _shares / _sigma_d: pre-computed values from score_plan to avoid redundant work.
    _p_wins: pre-built (M, n) win-prob matrix shared with score_hinge_chance.

    Returns:
        p_dem_maj   -- P(Dems win strict majority; no ties)
        p_rep_maj   -- P(Reps win strict majority; no ties)
        dem_penalty -- (1 - p_dem_maj)^1.5 * 100
        rep_penalty -- (1 - p_rep_maj)^1.5 * 100

    Both probabilities are clamped to [0, 1]; see ``shortfall_penalty``.
    """
    if _sigma_d is None:
        _sigma_d = k_to_sigma(win_prob_at_55)
    if _shares is None:
        _shares, _ = district_dem_shares(assignment, dem_votes, gop_votes, n_districts)
    majority = n_districts // 2 + 1   # strict majority: more seats than opponent, no ties

    if _p_wins is None:
        _p_wins = build_p_wins_matrix(_shares, _sigma_d, swing_sigma)
    p_per_node_dem = _poisson_binomial_ge_batched(_p_wins, majority)  # (M,)
    p_dem = _clamp_prob(float(np.dot(_GH_WEIGHTS, p_per_node_dem)) / _GH_NORM)

    if n_districts % 2 == 1:
        # Odd districts: no ties possible, so p_rep = 1 - p_dem
        p_rep = 1.0 - p_dem
    else:
        # Even districts: ties are possible, need separate calculation
        # P(R majority) = P(D wins <= n//2 - 1) = 1 - P(D wins >= n//2)
        tie_threshold = n_districts // 2
        p_per_node_tie = _poisson_binomial_ge_batched(_p_wins, tie_threshold)
        p_dem_ge_tie = float(np.dot(_GH_WEIGHTS, p_per_node_tie)) / _GH_NORM
        p_rep = 1.0 - p_dem_ge_tie
    # p_dem_ge_tie can round past 1 the same way, which would leave p_rep a
    # hair below zero on screen.
    p_rep = _clamp_prob(p_rep)

    return p_dem, p_rep, shortfall_penalty(p_dem), shortfall_penalty(p_rep)


# ── Seats-votes-curve metrics (Partisan Bias, Partisan Gini) ──
# All three read the smooth expected D seat share under a uniform partisan swing:
#   S(v) = mean_i Phi((share_i + (v - v0) - 0.5) / sigma_comb)
# with v0 the statewide two-party D share. Same Phi/sigma model as EG-robust, so
# they stay continuous (good for Metropolis) and consistent with the partisan
# stack. Pure functions of the shared per-iteration data; return (raw, penalty).

_GINI_BOUND: float = 0.12      # partisan-Gini area at which the penalty saturates to 100
_GINI_GRID = np.arange(0.35, 0.6501, 0.02)   # statewide vote grid for the S-V curve


def _statewide_dem_share(shares: np.ndarray, total_d: np.ndarray) -> float:
    """Vote-weighted statewide two-party Dem share."""
    tv = float(total_d.sum())
    return float((shares * total_d).sum() / tv) if tv > 0.0 else 0.5


def _seat_curve(shares: np.ndarray, sigma: float, deltas: np.ndarray) -> np.ndarray:
    """Expected D seat share at each uniform swing in `deltas` (vectorized).

    row j = mean_i Phi((share_i + deltas[j] - 0.5) / sigma).
    """
    return ndtr((shares[None, :] + deltas[:, None] - 0.5) / sigma).mean(axis=1)


def score_partisan_bias(
    shares: np.ndarray,
    total_d: np.ndarray,
    sigma_comb: float,
    mode: str = "fair",          # "fair" | "favor_dem" | "favor_rep"
    bound: float = 0.25,
    quadratic_penalty: bool = False,
    _vote_share: float | None = None,
) -> tuple[float, float]:
    """Partisan bias: D seat-share surplus at a hypothetical 50/50 statewide vote.

    raw = 0.5 - S(0.5); raw > 0 means the map favors R (R holds a seat majority at
    a tied vote), raw < 0 favors D. Uses the same fair/favor_dem/favor_rep,
    bound, and optional-square mapping as EG.

    Returns (raw, penalty in [0, 100]).
    """
    v0 = _statewide_dem_share(shares, total_d) if _vote_share is None else _vote_share
    # One swing point needs no 2-D broadcast or axis-wise reduction.
    s50 = float(ndtr((shares + (0.5 - v0) - 0.5) / sigma_comb).mean())
    raw = 0.5 - s50
    if mode == "favor_dem":
        d = max(0.0, min(1.0, (raw + bound) / (2.0 * bound)))
    elif mode == "favor_rep":
        d = max(0.0, min(1.0, (bound - raw) / (2.0 * bound)))
    else:  # "fair"
        d = min(1.0, abs(raw) / bound)
    penalty = (d * d if quadratic_penalty else d) * 100.0
    return raw, penalty


def score_partisan_gini(
    shares: np.ndarray,
    total_d: np.ndarray,
    sigma_comb: float,
    _vote_share: float | None = None,
) -> tuple[float, float]:
    """Partisan Gini: area between the S-V curve and its reflection 1 - S(1 - v).

    Unsigned symmetry measure (fair-only): 0 = perfectly symmetric. Trapezoid over
    _GINI_GRID; penalty = min(1, area / _GINI_BOUND) * 100.

    Returns (area, penalty in [0, 100]).
    """
    v0 = _statewide_dem_share(shares, total_d) if _vote_share is None else _vote_share
    # _GINI_GRID is symmetric about 0.5, so the reflection 1 - S(1 - v) is exactly
    # the forward curve reversed: S(1 - GRID[j]) = S(GRID[n-1-j]). One seat-curve
    # sweep suffices; diff[j] = |S[j] - (1 - S[n-1-j])| = |S[j] + S[n-1-j] - 1|.
    s = _seat_curve(shares, sigma_comb, _GINI_GRID - v0)
    diff = np.abs(s + s[::-1] - 1.0)
    area = float(np.sum((diff[:-1] + diff[1:]) * np.diff(_GINI_GRID)) / 2.0)
    d = min(1.0, area / _GINI_BOUND)
    return area, d * 100.0
