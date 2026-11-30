"""Re-anchored weights: hold a goal's influence, not its weight.

A weight is set once, before the run, and then means something different for
the rest of it. ``weight * penalty`` is a contribution, and the penalties move:
Compactness starts at 56 and ends near 8, so a weight that bought a seventh of
the total at iteration 1 buys a fiftieth at iteration 100,000. The search ends
up optimizing whatever happens to still be large, which is rarely what the
person asked for and never what they set.

``mosaic.collinearity`` measures that drift; this acts on it. At each epoch
boundary the steering weights are nudged so the goals keep the standing the
user gave them, in one of two senses:

* **level** -- hold each goal's *contribution* where it started:
  ``w_k = w0_k * (p_start_k / p_k) ** gamma`` over the epoch's mean penalty.
  At gamma 1 a penalty that halved gets twice the weight, which holds the
  contribution exactly; at 0.5 it gets half of that correction; at 0 nothing
  changes; a negative gamma leans the other way, which is what someone who
  wants the easy goals finished first would ask for.

* **influence** -- hold each goal's share of what the search is *deciding*.
  The level a penalty sits at is not what a weight buys: a large penalty that
  never moves decides nothing. So the target is a share of
  ``w' C w``, the variance of the weighted sum the Metropolis test compares,
  and the weights that hit a target share vector ``s`` are the minimum of

      f(w) = 0.5 w'Cw - sum_k s_k ln w_k

  a strictly convex problem on w > 0 whose stationary condition is exactly
  ``w_k (C w)_k = s_k``: the influence shares *are* the targets. It is solved
  by cyclical coordinate descent, each coordinate in closed form.

  The obvious alternative -- multiply each weight by (target share / measured
  share) and iterate -- is not used, and not for tidiness: it oscillates.
  Where two goals conflict, raising one's weight lowers the other's measured
  share, which raises that one next round, which lowers the first; the pair
  rings instead of settling. Minimizing one convex function cannot do that.

Both modes are bounded the same way: the result is clamped to a band around
the user's own weights, and then every weight is multiplied by one common
factor chosen so the current plan's steering total is unchanged. That last
step is what keeps the annealing temperature meaningful -- a temperature is a
scale on score differences, so a re-anchor that left the total's magnitude
alone needs no temperature rescale, and the chain carries on without a
discontinuity.

Numpy only. No Dear PyGui, no shared state: a pure function of the epoch and
the user's weights, which is what lets the tests pin it down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MODES: tuple[str, ...] = ("off", "level", "influence")

# A mean penalty at or below this is treated as "there is nothing left to
# measure here": the ratio it would produce is noise, not a correction. The
# floor is relative to the term's own starting penalty, because the penalties
# are on wildly different scales, with an absolute backstop for a score whose
# starting plan was already perfect on it.
_FLOOR_REL = 1e-3
_FLOOR_ABS = 1e-9

# Coordinate descent: sweeps at most, and the relative movement over a sweep
# below which the solve has settled. Twenty-two coordinates converge in a
# handful of sweeps; the cap is only here so nothing in this module can run
# without a bound.
_MAX_SWEEPS = 200
_TOL = 1e-10


@dataclass(frozen=True)
class Reanchor:
    """One re-anchor, as applied.

    ``weights`` are the new steering weights. ``relative`` is each weight
    over the user's own, *before* the common rescale -- the clamp's band is on
    this, so it is what says whether the clamp bound a term. ``scale`` is that
    common factor, and ``steer_total`` the total it was chosen to preserve.
    """

    weights: dict[str, float]
    relative: dict[str, float]
    scale: float
    steer_total: float
    held: tuple[str, ...]        # terms left where they were


def level_weights(base: dict[str, float], start: dict[str, float],
                  mean: dict[str, float], gamma: float) -> dict[str, float]:
    """``w0 * (p_start / p) ** gamma``, before clamping and rescaling.

    A term whose starting penalty was zero has no level to hold, and one
    whose mean over the epoch is at the floor has nothing left to measure;
    both keep their weight.
    """
    out: dict[str, float] = {}
    for term, w0 in base.items():
        p0 = float(start.get(term, 0.0))
        p = float(mean.get(term, 0.0))
        floor = max(_FLOOR_ABS, _FLOOR_REL * p0)
        if p0 <= 0.0 or p <= floor:
            out[term] = w0
            continue
        out[term] = w0 * (p0 / p) ** gamma
    return out


def target_shares(base: dict[str, float], start: dict[str, float]
                  ) -> dict[str, float]:
    """The shares influence mode aims at: the level shares the user's own
    weights had on the starting plan, normalized.

    The starting plan is the anchor because it is the one plan whose penalties
    the person's weights were set against -- the only moment at which "what I
    set" and "what it buys" agree.
    """
    raw = {t: max(0.0, float(w) * float(start.get(t, 0.0)))
           for t, w in base.items()}
    total = sum(raw.values())
    if total <= 0.0:
        return {t: 0.0 for t in raw}
    return {t: v / total for t, v in raw.items()}


def solve_influence(cov: np.ndarray, shares: np.ndarray,
                    start: np.ndarray) -> np.ndarray:
    """Minimize ``0.5 w'Cw - sum s_k ln w_k`` by cyclical coordinate descent.

    One coordinate at a time, in closed form: holding the others, the
    derivative is ``C_ii w_i + b - s_i / w_i = 0`` with
    ``b = sum_{j != i} C_ij w_j``, whose positive root is

        w_i = (-b + sqrt(b^2 + 4 C_ii s_i)) / (2 C_ii)

    Started from ``start`` -- the weights in force -- so a settled run moves
    hardly at all, and the descent never has to cross the whole space.
    """
    w = np.array(start, dtype=np.float64, copy=True)
    n = len(w)
    if n == 0:
        return w
    diag = np.diag(cov)
    for _sweep in range(_MAX_SWEEPS):
        moved = 0.0
        for i in range(n):
            c = float(diag[i])
            s = float(shares[i])
            if c <= 0.0 or s <= 0.0:
                continue        # no curvature, or no target: leave it alone
            b = float(cov[i] @ w) - c * w[i]
            new = (-b + math.sqrt(b * b + 4.0 * c * s)) / (2.0 * c)
            if not math.isfinite(new) or new <= 0.0:
                continue
            moved = max(moved, abs(new - w[i]) / max(w[i], 1e-300))
            w[i] = new
        if moved < _TOL:
            break
    return w


def reanchor(mode: str, base: dict[str, float], steer: dict[str, float],
             start: dict[str, float], epoch, *, gamma: float = 1.0,
             clamp: float = 4.0, damping: float = 0.5) -> Reanchor | None:
    """New steering weights from one closed epoch, or None when there is
    nothing to do.

    ``base`` is the user's own weights, ``steer`` the ones in force, ``start``
    the starting plan's penalties, and ``epoch`` a
    ``mosaic.collinearity.EpochReport``. A term the epoch reports inactive
    keeps the weight it has: with no movement there is nothing to measure and
    nothing to hold.
    """
    if mode not in ("level", "influence") or epoch is None:
        return None
    terms = [t for t in base if t in steer]
    if not terms:
        return None

    if mode == "level":
        want = level_weights({t: base[t] for t in terms}, start,
                             epoch.mean_penalty, gamma)
        held = tuple(t for t in terms
                     if want[t] == base[t] and steer[t] != base[t])
    else:
        want, held = _influence_target(terms, base, steer, start, epoch)
        if want is None:
            return None

    # Damped in log space: a move of `damping` of the way there, which is a
    # ratio rather than a difference, because a weight's meaning is
    # multiplicative. Damping keeps the schedule from chasing an epoch's
    # sampling noise.
    d = min(1.0, max(0.0, float(damping)))
    moved = {}
    for t in terms:
        old, new = float(steer[t]), float(want[t])
        if old <= 0.0 or new <= 0.0 or not math.isfinite(new):
            moved[t] = old
        else:
            moved[t] = math.exp((1.0 - d) * math.log(old) + d * math.log(new))

    # Clamped to a band around the user's own weights, so a long run cannot
    # walk a weight somewhere the person would not recognize however the
    # penalties behave.
    band = max(1.0, float(clamp))
    relative = {}
    clamped = {}
    for t in terms:
        w0 = float(base[t])
        if w0 <= 0.0:
            clamped[t], relative[t] = moved[t], 1.0
            continue
        ratio = min(band, max(1.0 / band, moved[t] / w0))
        relative[t] = ratio
        clamped[t] = w0 * ratio

    # One common factor, so the current plan's steering total is what it was.
    # Relative weights -- the whole point of the exercise -- are untouched by
    # it, and the annealing temperature stays in the units it was set in.
    pen = {t: float(epoch.mean_penalty.get(t, 0.0)) for t in terms}
    before = sum(float(steer[t]) * pen[t] for t in terms)
    after = sum(clamped[t] * pen[t] for t in terms)
    scale = before / after if after > 0.0 and before > 0.0 else 1.0
    weights = {t: clamped[t] * scale for t in terms}
    return Reanchor(weights=weights, relative=relative, scale=scale,
                    steer_total=before, held=held)


def _influence_target(terms, base, steer, start, epoch):
    """The weights influence mode is aiming at, and the terms held back.

    The solve runs over the epoch's active terms only: an inactive one has no
    variance to take a share of, so it is held and its target share is left
    out of the normalization rather than demanded of a term that cannot
    deliver it.
    """
    active = [t for t in epoch.all.terms if t in set(terms)]
    shares = target_shares({t: base[t] for t in terms}, start)
    if not active or not any(shares[t] > 0.0 for t in active):
        return None, ()
    index = {t: i for i, t in enumerate(epoch.all.terms)}
    rows = [index[t] for t in active]
    cov = np.asarray(epoch.all.cov, dtype=np.float64)[np.ix_(rows, rows)]
    # Renormalized over the terms that can actually take a share. The scale of
    # s sets the scale of w (f is minimized where w (C w) = s), and the common
    # rescale afterwards removes that scale anyway -- so what matters here is
    # the ratios, and leaving an unreachable target in would distort them.
    sub = np.array([shares[t] for t in active], dtype=np.float64)
    total = float(sub.sum())
    if total <= 0.0:
        return None, ()
    sub /= total
    # Scaled to the weights in force, so "no change needed" is the fixed
    # point rather than a particular magnitude.
    w_now = np.array([float(steer[t]) for t in active], dtype=np.float64)
    denom = float(w_now @ (cov @ w_now))
    if denom > 0.0:
        sub = sub * denom
    solved = solve_influence(cov, sub, w_now)
    want = {t: float(steer[t]) for t in terms}
    for t, w in zip(active, solved, strict=True):
        if math.isfinite(w) and w > 0.0:
            want[t] = float(w)
    return want, tuple(t for t in terms if t not in set(active))
