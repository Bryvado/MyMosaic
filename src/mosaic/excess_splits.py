"""Per-county counts for the map's county layers and their views.

Two counts, both from one county x district tally:

* Excess splits, the count Classic Splitting scores
  (mosaic.scoring.county_splits):

      excess[c] = max(0, touching[c] - ceil(P_c / I))

* Texas House county rule violations, the V of mosaic.county_rule, with
  its classes (Exact fit, Small, Surplus) and offending pieces; see that
  module for the definitions and their legal basis.

The tally is mosaic.county_rule's RuleTally, which the rule keeps up to date
move by move, plus the population of each piece. CountyTally advances both
from the last plan it saw, so a map refresh does not rebuild them from every
precinct.

No Dear PyGui here, and nothing the search reads: these layers are display
only and cannot change a run.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from mosaic.county_rule import (
    DEFAULT_LEGAL_VARIATION,
    RuleTally,
    offending_pieces,
    piece_populations,
    rows_from,
    violation_histogram,
)

# The shared red ramp: (lowest count in the bin, label, RGB). A county is
# coloured by the last bin its count reaches; both layers, the County Rule
# status widget's histogram and its legend use it. Opaque, so a line reads over any fill.
EXCESS_BINS = (
    (1, "1", (244, 150, 140)),      # light red
    (2, "2", (222, 60, 50)),        # medium red
    (3, "3+", (140, 0, 10)),        # deep red
)
# One outline width for every county, in screen pixels, whatever the zoom.
EXCESS_LINE_WIDTH = 2.5
# An offending piece: its own thin outline, and diagonal hatching this many
# pixels apart, this many thick, in its county's colour.
PIECE_LINE_WIDTH = 1.0
HATCH_SPACING = 6
HATCH_WIDTH = 2


def allowances(county_pops, ideal_pop: float) -> np.ndarray:
    """Districts each county may touch: ceil(population / ideal)."""
    pops = np.asarray(county_pops, dtype=np.float64)
    return np.ceil(pops / max(float(ideal_pop), 1.0)).astype(np.int32)


def excess_from_touches(touches, allowed) -> np.ndarray:
    return np.maximum(0, np.asarray(touches, dtype=np.int32)
                      - np.asarray(allowed, dtype=np.int32))


def count_bin(counts) -> np.ndarray:
    """Index into EXCESS_BINS for each count, -1 for 0 (not drawn)."""
    counts = np.asarray(counts)
    out = np.full(counts.shape, -1, dtype=np.int32)
    for i, (low, _label, _rgb) in enumerate(EXCESS_BINS):
        out[counts >= low] = i
    return out




@njit(cache=True)
def _move_pops(old, new, county_ids, pops, piece_pop):
    for i in range(len(old)):
        a = old[i]
        b = new[i]
        if a != b:
            c = county_ids[i]
            piece_pop[c, a] -= pops[i]
            piece_pop[c, b] += pops[i]


class CountyTally:
    """Per-county counts for the plan most recently given to ``update``."""

    def __init__(self, county_ids, populations):
        self.county_ids = np.ascontiguousarray(county_ids, dtype=np.int32)
        self.populations = np.ascontiguousarray(populations, dtype=np.float64)
        self._tally = None
        self._plan = None
        self._n_districts = 0
        self.legal = None
        self.piece_pop = None
        self.allowed = None            # Classic Splitting's ceil(P / I)
        self.excess = None
        self._pieces = None            # offending pieces, worked out on demand

    def matches(self, county_ids, populations) -> bool:
        return (county_ids is not None and populations is not None
                and len(county_ids) == len(self.county_ids)
                and np.array_equal(county_ids, self.county_ids)
                and np.array_equal(np.asarray(populations, dtype=np.float64),
                                   self.populations))

    def update(self, assignment, n_districts: int,
               legal: float = DEFAULT_LEGAL_VARIATION) -> "CountyTally":
        """Advance to ``assignment``: from the last plan when it has the same
        districts, rebuilt otherwise. ``legal`` is the county rule's legal
        variation, which decides its classes (not the run's tolerance)."""
        plan = np.ascontiguousarray(assignment, dtype=np.int32)
        n_districts = max(int(n_districts), int(plan.max()) + 1 if len(plan) else 0)
        if (self._tally is None or n_districts != self._n_districts
                or len(plan) != len(self._plan)):
            ideal = float(self.populations.sum()) / max(n_districts, 1)
            self._tally = RuleTally(self.county_ids, self.populations,
                                    n_districts, ideal, legal, plan)
            self._n_districts = n_districts
            self.legal = float(legal)
            self.allowed = allowances(self._tally.county_pops, ideal)
            self.piece_pop = piece_populations(
                plan, self.county_ids, self.populations,
                len(self._tally.county_pops), n_districts)
        elif float(legal) != self.legal:
            self.legal = float(legal)
            self._tally.reclassify(legal)
            if not np.array_equal(plan, self._plan):
                self._tally.move(self._plan, plan)
                _move_pops(self._plan, plan, self.county_ids,
                           self.populations, self.piece_pop)
        elif not np.array_equal(plan, self._plan):
            self._tally.move(self._plan, plan)
            _move_pops(self._plan, plan, self.county_ids, self.populations,
                       self.piece_pop)
        else:
            return self
        self._plan = plan.copy()
        self.excess = excess_from_touches(self._tally.touches, self.allowed)
        self._pieces = None
        return self

    # ── Reading it ───────────────────────────────────────────────────────────

    @property
    def county_pops(self):
        return self._tally.county_pops

    @property
    def touches(self):
        return self._tally.touches

    @property
    def violations(self) -> np.ndarray:
        """The county rule's violations per county; sums to its V."""
        return self._tally.viol

    @property
    def V(self) -> int:
        return int(self._tally.V)

    @property
    def rule(self) -> RuleTally:
        return self._tally

    def inside(self) -> np.ndarray:
        """Districts wholly inside each county."""
        return self._tally.inside()

    def contested(self) -> np.ndarray:
        return self._tally.contested()

    def histogram(self) -> list[int]:
        """Contested counties with 0, 1, 2, 3+ violations."""
        return violation_histogram(self._tally.viol, self.contested())

    def pieces(self) -> np.ndarray:
        """(C, D) bool: the rule's offending pieces."""
        if self._pieces is None:
            t = self._tally
            self._pieces = offending_pieces(t.cells, self.piece_pop,
                                            t.district_counties, t.kind)
        return self._pieces

    def excess_rows(self) -> list[dict]:
        """Counties with excess > 0, most excess first, then most people."""
        rows = [{"county": int(c), "population": float(self.county_pops[c]),
                 "allowed": int(self.allowed[c]),
                 "touching": int(self.touches[c]),
                 "excess": int(self.excess[c])}
                for c in np.flatnonzero(self.excess > 0)]
        rows.sort(key=lambda r: (-r["excess"], -r["population"], r["county"]))
        return rows

    def rule_rows(self) -> list[dict]:
        """Counties with violations > 0, most first, then most people (see
        mosaic.county_rule.rows_from)."""
        return rows_from(self._tally, self.piece_pop, self.pieces())
