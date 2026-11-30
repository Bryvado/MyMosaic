"""Do the goals pull together, or against each other?

A run minimizes one weighted sum of penalties, and the weights are set as if
the penalties were independent levers. They are not. Compactness and County
Congruence usually move the same way: a proposal that tidies a boundary tends
to unsplit a county too, so two weights are buying one direction and the
budget spent on the second is largely wasted. Proportionality and Expected
Seats move opposite ways, so the two weights are a tug of war whose outcome
the person never set. Neither shows up anywhere in the interface: both read as
"my goals are being served" on the contributions panel, because a share of the
total says nothing about whether two shares are the same purchase.

What distinguishes the cases is the *covariance of penalty changes over
proposals*. The optimizer only ever sees differences: a proposal is accepted
or rejected on `sum_k w_k * (p_k(proposed) - p_k(current))`. So the vector of
those differences is the observation worth keeping, and over an epoch of
proposals its covariance `C` says what the weights are really doing:

* `corr` -- which goals move together. +1 means one lever with two labels.
* effective objectives, `sum(eig)^2 / sum(eig^2)` over the correlation
  matrix's eigenvalues: how many independent directions the search actually
  has. Twelve scores switched on that collapse to three is worth knowing.
* VIF per term, the diagonal of the inverted correlation matrix: how much of
  one goal's movement the others already explain.
* influence share, `w_k * (C w)_k / (w' C w)`: the share of the *variance of
  the decision* that each term accounts for. This is the honest answer to
  "which goal is driving the search", and it is not the share of the total: a
  large penalty that never moves decides nothing, and a small one that moves
  against the rest can decide everything.

Kept for all proposals and, separately, for the accepted ones. The first is
what the weights face; the second is what the chain actually did, and the two
differing is itself the finding.

Numpy only. No Dear PyGui, no locking (the caller holds the lock it needs),
and the same conventions as ``mosaic.history``: fixed-size state, running
sums rather than retained observations, and a summary produced on demand.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

import numpy as np

# The three proposal kinds a run can make, in the order the CSV counts them.
MOVES: tuple[str, ...] = ("flip", "recom2", "recom3")

# A term whose penalty did not move over an epoch has no covariance with
# anything: its row would be all zeros and the correlation matrix would be
# singular in a way no ridge should paper over. It is left out and named
# instead. The test is absolute and relative at once, because the penalties
# are on wildly different scales (cut edges in the hundreds, Partisan Gini in
# single digits) and a per-term absolute floor would be arbitrary.
_VAR_FLOOR = 1e-12
_VAR_REL = 1e-10

# Added to the correlation matrix's diagonal before inverting. The diagonal is
# 1 by construction, so this is a scale-free nudge: enough to make a
# near-duplicated pair invertible, small enough to leave a VIF of 4 reading as
# 4 rather than 3.9.
RIDGE = 1e-8


@dataclass(frozen=True)
class SetStats:
    """What one set of observations (all proposals, or the accepted ones)
    says. ``terms`` are the active ones, in the log's fixed order; the
    matrices are over those and in that order."""

    n: int
    terms: tuple[str, ...]
    inactive: tuple[str, ...]
    mean: dict[str, float]            # mean penalty change
    corr: np.ndarray                  # (m, m) correlation, 1 on the diagonal
    cov: np.ndarray                   # (m, m) covariance of penalty changes
    effective: float                  # effective independent objectives
    vif: dict[str, float]
    influence: dict[str, float]       # shares over the active terms; sum 1

    def r(self, a: str, b: str) -> float:
        """The correlation between two active terms."""
        i, j = self.terms.index(a), self.terms.index(b)
        return float(self.corr[i, j])


@dataclass(frozen=True)
class EpochReport:
    """One epoch, closed."""

    iteration: int                    # where the epoch ended
    start: int                        # where it began
    n: int                            # valid proposals observed
    by_move: dict[str, int]
    weights: dict[str, float]         # the steering weights in force
    mean_penalty: dict[str, float]    # mean level over the epoch, per term
    all: SetStats
    accepted: SetStats


class _Sums:
    """Running first and second moments of a vector, for one set."""

    def __init__(self, m: int):
        self.n = 0
        self._s = np.zeros(m, dtype=np.float64)
        self._ss = np.zeros((m, m), dtype=np.float64)

    def add(self, x: np.ndarray) -> None:
        self.n += 1
        self._s += x
        # outer(x, x) accumulated in place: the one allocation per proposal
        # this module makes, and it is m x m with m at most ~22.
        self._ss += np.outer(x, x)

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """(mean, covariance). The covariance is the sample one (n - 1);
        with fewer than two observations it is all zeros."""
        if self.n == 0:
            return self._s.copy(), self._ss.copy()
        mean = self._s / self.n
        if self.n < 2:
            return mean, np.zeros_like(self._ss)
        cov = (self._ss - np.outer(self._s, self._s) / self.n) / (self.n - 1)
        # Symmetrize: the accumulation is symmetric in exact arithmetic and
        # the eigenvalue solver below is entitled to assume it.
        return mean, (cov + cov.T) * 0.5


def _active(cov: np.ndarray) -> np.ndarray:
    """Indices of the terms whose penalty moved over the epoch."""
    var = np.diag(cov)
    floor = max(_VAR_FLOOR, _VAR_REL * float(var.max(initial=0.0)))
    return np.flatnonzero(var > floor)


def _correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def effective_objectives(corr: np.ndarray) -> float:
    """How many independent directions a correlation matrix describes.

    ``sum(eig)^2 / sum(eig^2)``: m when the terms are uncorrelated, 1 when
    they are one lever under m names. The participation-ratio form, so a
    term that is nearly but not quite a duplicate counts as a fraction
    rather than being thresholded in or out.
    """
    if corr.size == 0:
        return 0.0
    eig = np.linalg.eigvalsh(corr)
    # Rounding can put a tiny eigenvalue just below zero on a
    # near-singular matrix; it is zero, and squaring it would add noise.
    eig = np.clip(eig, 0.0, None)
    denom = float((eig * eig).sum())
    if denom <= 0.0:
        return 0.0
    return float(eig.sum()) ** 2 / denom


def variance_inflation(corr: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """VIF per term: the diagonal of the inverted correlation matrix.

    1 means the others say nothing about this term; 10 is the usual line
    beyond which a weight is not separately identified. A ridge is added
    first, because a duplicated term makes the matrix exactly singular and
    "infinite" is a worse answer than "very large".
    """
    if corr.size == 0:
        return np.zeros(0, dtype=np.float64)
    m = corr.shape[0]
    inv = np.linalg.inv(corr + ridge * np.eye(m))
    return np.clip(np.diag(inv), 1.0, None)


def influence_shares(cov: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``w_k * (C w)_k / (w' C w)`` per term: shares that sum to 1.

    The decomposition of the variance of the weighted sum the optimizer
    compares. A share can be negative -- that is a term pulling against the
    rest, and hiding it would hide the finding -- which is why these are
    shares of a signed decomposition rather than of a sum of magnitudes.
    """
    if cov.size == 0:
        return np.zeros(0, dtype=np.float64)
    cw = cov @ weights
    denom = float(weights @ cw)
    if not math.isfinite(denom) or abs(denom) <= 0.0:
        return np.zeros_like(weights)
    return weights * cw / denom


def _stats(sums: _Sums, terms: tuple[str, ...], weights: np.ndarray,
           ridge: float) -> SetStats:
    mean, cov = sums.moments()
    keep = _active(cov)
    names = tuple(terms[i] for i in keep)
    inactive = tuple(t for i, t in enumerate(terms) if i not in set(keep.tolist()))
    sub = cov[np.ix_(keep, keep)]
    corr = _correlation(sub) if sub.size else sub
    vif = variance_inflation(corr, ridge)
    shares = influence_shares(sub, weights[keep])
    return SetStats(
        n=sums.n,
        terms=names,
        inactive=inactive,
        mean={t: float(mean[i]) for i, t in enumerate(terms)},
        corr=corr,
        cov=sub,
        effective=effective_objectives(corr),
        vif=dict(zip(names, (float(v) for v in vif), strict=True)),
        influence=dict(zip(names, (float(s) for s in shares), strict=True)),
    )


class DeltaLog:
    """One observation per valid proposal, summarized once per epoch.

    ``terms`` fixes the order of every vector, matrix and column this log
    produces, and does not change for the life of a run: a term switched off
    mid-run would otherwise renumber the matrix under the reader. The weights
    may change -- a re-anchored run changes them every epoch -- so they are
    handed over at each epoch boundary rather than kept.
    """

    def __init__(self, terms, epoch: int, ridge: float = RIDGE):
        self.terms: tuple[str, ...] = tuple(terms)
        self.epoch = max(1, int(epoch))
        self.ridge = float(ridge)
        self.start = 0
        self._all = _Sums(len(self.terms))
        self._acc = _Sums(len(self.terms))
        self._by_move = dict.fromkeys(MOVES, 0)
        # Running sum of the *levels*, for the mean penalty a re-anchor needs.
        self._level = np.zeros(len(self.terms), dtype=np.float64)
        self._levels = 0

    # ── Recording ────────────────────────────────────────────────────────────

    def observe(self, delta, accepted: bool, move: str,
                level=None) -> None:
        """One valid proposal: the penalty changes it would make, whether it
        was taken, and which kind of move made it.

        ``level`` is the proposal's own penalties, kept only for their mean
        over the epoch (what a level-mode re-anchor reads). A move name the
        log does not know is counted nowhere rather than raising: a new
        proposal kind is not a reason to end a run.
        """
        x = np.asarray(delta, dtype=np.float64)
        if x.shape != (len(self.terms),):
            raise ValueError(
                f"expected {len(self.terms)} penalty changes, got {x.shape}")
        self._all.add(x)
        if accepted:
            self._acc.add(x)
        if move in self._by_move:
            self._by_move[move] += 1
        if level is not None:
            self._level += np.asarray(level, dtype=np.float64)
            self._levels += 1

    @property
    def n(self) -> int:
        return self._all.n

    def due(self, iteration: int) -> bool:
        """Whether ``iteration`` ends the current epoch."""
        return iteration - self.start >= self.epoch

    # ── Reading ──────────────────────────────────────────────────────────────

    def close(self, iteration: int, weights: dict[str, float]
              ) -> EpochReport | None:
        """Summarize the epoch and begin a new one at ``iteration``.

        None when nothing was observed -- a chain whose proposals were all
        invalid has nothing to say -- and the epoch simply restarts.
        """
        n = self._all.n
        report = None
        if n:
            w = np.array([float(weights.get(t, 0.0)) for t in self.terms],
                         dtype=np.float64)
            mean_level = (self._level / self._levels if self._levels
                          else np.zeros(len(self.terms)))
            report = EpochReport(
                iteration=int(iteration),
                start=int(self.start),
                n=n,
                by_move=dict(self._by_move),
                weights={t: float(w[i]) for i, t in enumerate(self.terms)},
                mean_penalty={t: float(mean_level[i])
                              for i, t in enumerate(self.terms)},
                all=_stats(self._all, self.terms, w, self.ridge),
                accepted=_stats(self._acc, self.terms, w, self.ridge),
            )
        self.start = int(iteration)
        self._all = _Sums(len(self.terms))
        self._acc = _Sums(len(self.terms))
        self._by_move = dict.fromkeys(MOVES, 0)
        self._level = np.zeros(len(self.terms), dtype=np.float64)
        self._levels = 0
        return report


# ── The log on disk ──────────────────────────────────────────────────────────

@dataclass
class EpochCsv:
    """One row per epoch, written as the run goes.

    The header is fixed by the term list at run start, so the file is a
    rectangle whichever scores were on: a term that went inactive in one
    epoch leaves its cells empty rather than shifting the columns.
    """

    path: object
    terms: tuple[str, ...]
    _file: object = field(default=None, repr=False)
    _writer: object = field(default=None, repr=False)

    def _header(self) -> list[str]:
        cols = ["iteration", "epoch_start", "n_proposals", "n_accepted"]
        cols += [f"n_{m}" for m in MOVES]
        cols += ["all_effective_objectives", "accepted_effective_objectives"]
        for t in self.terms:
            cols += [f"{t}_weight", f"{t}_penalty"]
        for prefix in ("all", "accepted"):
            for t in self.terms:
                cols += [f"{prefix}_{t}_vif", f"{prefix}_{t}_influence"]
        for prefix in ("all", "accepted"):
            for i, a in enumerate(self.terms):
                for b in self.terms[i + 1:]:
                    cols.append(f"{prefix}_r_{a}__{b}")
        return cols

    def open(self) -> None:
        import os

        os.makedirs(os.path.dirname(str(self.path)) or ".", exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._header())
        self._file.flush()

    def write(self, report: EpochReport) -> None:
        """One epoch. A no-op before ``open``, so a run that could not create
        the file carries on without it."""
        if self._writer is None:
            return
        row: list = [report.iteration, report.start, report.n,
                     report.accepted.n]
        row += [report.by_move.get(m, 0) for m in MOVES]
        row += [_num(report.all.effective), _num(report.accepted.effective)]
        for t in self.terms:
            row += [_num(report.weights.get(t)),
                    _num(report.mean_penalty.get(t))]
        for stats in (report.all, report.accepted):
            for t in self.terms:
                row += [_num(stats.vif.get(t)), _num(stats.influence.get(t))]
        for stats in (report.all, report.accepted):
            index = {t: i for i, t in enumerate(stats.terms)}
            for i, a in enumerate(self.terms):
                for b in self.terms[i + 1:]:
                    ia, ib = index.get(a), index.get(b)
                    row.append("" if ia is None or ib is None
                               else _num(float(stats.corr[ia, ib])))
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = self._writer = None


def _num(value) -> str:
    """A number for the CSV; an empty cell for a term that was inactive."""
    if value is None:
        return ""
    x = float(value)
    if not math.isfinite(x):
        return ""
    return f"{x:.6g}"
