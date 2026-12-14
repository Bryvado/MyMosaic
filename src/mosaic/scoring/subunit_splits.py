"""Wasserman rule 5: sub-unit (city / town) splits within counties.

Rule 5 applies within each county, so the thing that may be split is a
*piece*: the units of one sub-unit inside one county. A sub-unit that crosses
a county line is two pieces, one per county. Units whose sub-unit is "none"
(not in any city or town) belong to no piece and are never counted.

For each piece p with population P_p > 0, against the ideal I and the rule's
tolerance t:

    touches[p] = districts holding any of the piece's population
    min_d[p]   = max(1, ceil(P_p / (I * (1 + t))))
    excess[p]  = max(0, touches[p] - min_d[p])

and the rule 5 violation is sum_p excess[p]. A piece too big for one
district must be split into at least min_d[p] districts; anything beyond that
is a split rule 5 asks to avoid. Pieces with no people never count.

The score is ``WASSERMAN_SCALE`` (10) per unit of excess, the same scale as
the rule 3 and rule 4 terms, with its own weight.

``SubunitCache`` keeps the piece x district population matrix of the accepted
plan and, for a proposal, adjusts only the rows of units that moved -- the
same contract as the compactness and perimeter caches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from mosaic.scoring.county_splits import WASSERMAN_SCALE

# A value in a sub-unit column that means "not in any sub-unit".
NONE_VALUES = frozenset({"", "none", "nan", "null", "<na>"})


def parse_subunits(values, names=None):
    """(ids, labels) for a sub-unit column.

    ``values`` is the column (strings or integers). "none", empty and NaN
    mean "not in any sub-unit" and get id -1. The others get ids 0..S-1 in
    sorted order of their text. ``labels`` names each sub-unit: the first
    non-empty value of ``names`` (a parallel name column, such as place_nm)
    among its units, else the value itself.
    """
    raw = list(values)
    text = np.empty(len(raw), dtype=object)
    for i, v in enumerate(raw):
        if v is None:
            text[i] = ""
            continue
        if isinstance(v, float):
            if math.isnan(v):
                text[i] = ""
                continue
            if v.is_integer():
                v = int(v)
        s = str(v).strip()
        text[i] = "" if s.lower() in NONE_VALUES else s
    keyed = np.array([t != "" for t in text], dtype=bool)
    ids = np.full(len(raw), -1, dtype=np.int32)
    labels: list[str] = []
    if keyed.any():
        uniq, inv = np.unique(text[keyed].astype(str), return_inverse=True)
        ids[keyed] = inv.astype(np.int32)
        labels = [str(u) for u in uniq]
        if names is not None:
            nm = list(names)
            found = [False] * len(labels)
            for i in np.flatnonzero(keyed):
                s = ids[i]
                if found[s]:
                    continue
                v = nm[i]
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    continue
                v = str(v).strip()
                if v and v.lower() not in NONE_VALUES:
                    labels[s] = v
                    found[s] = True
    return ids, labels


@dataclass
class SubunitData:
    """Per-run constants for rule 5 on one map.

    ``piece_of`` maps each unit to its piece, -1 for units in no sub-unit.
    Pieces are numbered by (county, sub-unit); without a county column every
    sub-unit is one piece.
    """
    piece_of: np.ndarray        # (n,) int64, -1 = no piece
    piece_pop: np.ndarray       # (P,) float64
    min_d: np.ndarray           # (P,) int64
    piece_subunit: np.ndarray   # (P,) int64
    piece_county: np.ndarray    # (P,) int64, -1 without counties
    n_subunits: int
    tolerance: float
    ideal: float
    subunit_names: list = field(default_factory=list)
    # How many counties (pieces) each sub-unit spans.
    subunit_n_counties: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.subunit_n_counties = np.bincount(self.piece_subunit,
                                              minlength=self.n_subunits)

    @property
    def n_pieces(self) -> int:
        return int(len(self.piece_pop))

    def piece_name(self, p: int, county_names=None) -> str:
        s = int(self.piece_subunit[p])
        name = (str(self.subunit_names[s]) if s < len(self.subunit_names)
                else str(s))
        c = int(self.piece_county[p])
        if c >= 0 and self.subunit_n_counties[s] > 1:
            cn = (str(county_names[c]) if county_names is not None
                  and c < len(county_names) else str(c))
            return f"{name} ({cn})"
        return name


def min_districts(piece_pop, ideal: float, tolerance: float) -> np.ndarray:
    """max(1, ceil(P / (I (1 + t)))) per piece."""
    cap = max(float(ideal) * (1.0 + float(tolerance)), 1e-9)
    pp = np.asarray(piece_pop, dtype=np.float64)
    # The small slack keeps a piece of exactly I (1 + t) people at one.
    need = np.ceil(pp / cap - 1e-9).astype(np.int64)
    return np.maximum(need, 1)


def build_subunit_data(subunit_ids, populations, ideal: float,
                       tolerance: float, county_ids=None,
                       subunit_names=None) -> SubunitData | None:
    """SubunitData for a map, or None when no unit is in a sub-unit."""
    sid = np.asarray(subunit_ids, dtype=np.int64)
    pops = np.asarray(populations, dtype=np.float64)
    keyed = sid >= 0
    n = len(sid)
    piece_of = np.full(n, -1, dtype=np.int64)
    if not keyed.any():
        return None
    n_sub = int(sid.max()) + 1
    if county_ids is not None:
        cid = np.asarray(county_ids, dtype=np.int64)
        key = cid[keyed] * n_sub + sid[keyed]
    else:
        cid = None
        key = sid[keyed]
    uniq, inv = np.unique(key, return_inverse=True)
    piece_of[keyed] = inv
    if cid is not None:
        piece_county = (uniq // n_sub).astype(np.int64)
        piece_subunit = (uniq % n_sub).astype(np.int64)
    else:
        piece_county = np.full(len(uniq), -1, dtype=np.int64)
        piece_subunit = uniq.astype(np.int64)
    piece_pop = np.bincount(inv, weights=pops[keyed], minlength=len(uniq))
    return SubunitData(
        piece_of=piece_of, piece_pop=piece_pop,
        min_d=min_districts(piece_pop, ideal, tolerance),
        piece_subunit=piece_subunit, piece_county=piece_county,
        n_subunits=n_sub, tolerance=float(tolerance), ideal=float(ideal),
        subunit_names=list(subunit_names or []))


# ── Counting ────────────────────────────────────────────────────────────────

@njit(cache=True)
def _piece_district_matrix(assignment, piece_of, pops, n_pieces, k):
    m = np.zeros((n_pieces, k), dtype=np.float64)
    for i in range(assignment.shape[0]):
        p = piece_of[i]
        if p >= 0:
            m[p, assignment[i]] += pops[i]
    return m


@njit(cache=True)
def _touches(matrix):
    n_pieces, k = matrix.shape
    out = np.zeros(n_pieces, dtype=np.int64)
    for p in range(n_pieces):
        t = 0
        for d in range(k):
            if matrix[p, d] > 0.0:
                t += 1
        out[p] = t
    return out


@njit(cache=True)
def _excess_total(touches, min_d, piece_pop):
    """(total excess, pieces split beyond their minimum)."""
    total = 0
    split = 0
    for p in range(touches.shape[0]):
        if piece_pop[p] <= 0.0:
            continue
        e = touches[p] - min_d[p]
        if e > 0:
            total += e
            split += 1
    return total, split


def piece_district_matrix(assignment, data: SubunitData, n_districts: int,
                          populations) -> np.ndarray:
    """(pieces, districts) population matrix for a plan."""
    return _piece_district_matrix(
        np.asarray(assignment, dtype=np.int64), data.piece_of,
        np.asarray(populations, dtype=np.float64), data.n_pieces,
        int(n_districts))


@dataclass(frozen=True)
class SubunitCounts:
    """Rule 5 on one plan."""
    excess: int              # sum of max(0, touches - min_d)
    split_pieces: int        # pieces with excess > 0
    touches: np.ndarray      # (P,) districts per piece
    excess_by_piece: np.ndarray  # (P,)


def subunit_counts(assignment, data: SubunitData, n_districts: int,
                   populations) -> SubunitCounts:
    """Rule 5 counted from scratch."""
    m = piece_district_matrix(assignment, data, n_districts, populations)
    touches = _touches(m)
    by_piece = np.where(data.piece_pop > 0,
                        np.maximum(touches - data.min_d, 0), 0)
    return SubunitCounts(int(by_piece.sum()), int((by_piece > 0).sum()),
                         touches, by_piece)


def subunit_score(excess: int) -> float:
    return WASSERMAN_SCALE * float(excess)


# ── Incremental ─────────────────────────────────────────────────────────────

@njit(cache=True)
def _moved_delta(old, new, piece_of, pops, matrix, touches, min_d, piece_pop,
                 rows, cols, vals):
    """Apply the moved units' population to ``matrix`` and ``touches`` in
    place, recording each cell's value before it changes so the changes can
    be undone exactly (``_undo``), and return
    (change in total excess, change in split pieces, number of changes)."""
    cnt = 0
    d_excess = 0
    d_split = 0
    for i in range(old.shape[0]):
        a = old[i]
        b = new[i]
        if a == b:
            continue
        p = piece_of[i]
        if p < 0:
            continue
        w = pops[i]
        if w == 0.0:
            continue
        before = touches[p]
        was_a = matrix[p, a] > 0.0
        rows[cnt] = p
        cols[cnt] = a
        vals[cnt] = matrix[p, a]
        cnt += 1
        matrix[p, a] -= w
        # Guard against rounding drift on what should be exactly zero.
        if matrix[p, a] < 1e-9 * max(1.0, piece_pop[p]):
            matrix[p, a] = 0.0
        if was_a and matrix[p, a] <= 0.0:
            touches[p] -= 1
        was_b = matrix[p, b] > 0.0
        rows[cnt] = p
        cols[cnt] = b
        vals[cnt] = matrix[p, b]
        cnt += 1
        matrix[p, b] += w
        if not was_b:
            touches[p] += 1
        after = touches[p]
        if piece_pop[p] > 0.0 and after != before:
            e0 = max(0, before - min_d[p])
            e1 = max(0, after - min_d[p])
            d_excess += e1 - e0
            d_split += int(e1 > 0) - int(e0 > 0)
    return d_excess, d_split, cnt


@njit(cache=True)
def _undo(matrix, rows, cols, vals, cnt):
    for j in range(cnt - 1, -1, -1):
        matrix[rows[j], cols[j]] = vals[j]


@dataclass(frozen=True)
class SubunitSnapshot:
    assignment: np.ndarray
    excess: int
    split_pieces: int
    generation: int
    owner: object


class SubunitCache:
    """Rule 5 of the accepted plan; a proposal adjusts only units that moved.

    Same contract as PerimeterCache: assignment arrays are borrowed and not
    mutated, a rejected proposal leaves the accepted state as it was, and
    only a snapshot from the current generation can be accepted.
    """

    def __init__(self, assignment: np.ndarray, data: SubunitData,
                 n_districts: int, populations):
        self.data = data
        self.k = int(n_districts)
        self.pops = np.asarray(populations, dtype=np.float64)
        self.matrix = piece_district_matrix(assignment, data, self.k, self.pops)
        self.touches = _touches(self.matrix)
        total, split = _excess_total(self.touches, data.min_d, data.piece_pop)
        self.generation = 0
        self.owner = object()
        self.current = SubunitSnapshot(np.asarray(assignment), int(total),
                                       int(split), 0, self.owner)
        n = len(self.pops)
        self._rows = np.empty(2 * n, dtype=np.int64)
        self._cols = np.empty(2 * n, dtype=np.int64)
        self._vals = np.empty(2 * n, dtype=np.float64)

    def _apply(self, old, new):
        d = self.data
        return _moved_delta(np.asarray(old, dtype=np.int64),
                            np.asarray(new, dtype=np.int64),
                            d.piece_of, self.pops, self.matrix, self.touches,
                            d.min_d, d.piece_pop, self._rows, self._cols,
                            self._vals)

    def propose(self, assignment: np.ndarray) -> SubunitSnapshot:
        old = self.current
        if assignment.shape != old.assignment.shape:
            raise ValueError("Invalid sub-unit assignment")
        touches = self.touches.copy()
        d_ex, d_split, cnt = self._apply(old.assignment, assignment)
        # Undo: the matrix and touches stay the accepted plan's.
        if cnt:
            _undo(self.matrix, self._rows, self._cols, self._vals, cnt)
        self.touches = touches
        return SubunitSnapshot(assignment, old.excess + int(d_ex),
                               old.split_pieces + int(d_split),
                               self.generation, self.owner)

    def accept(self, snapshot: SubunitSnapshot) -> None:
        if snapshot.owner is not self.owner or snapshot.generation != self.generation:
            raise ValueError("Cannot accept a foreign or stale sub-unit snapshot")
        self._apply(self.current.assignment, snapshot.assignment)
        self.current = snapshot
        self.generation += 1
