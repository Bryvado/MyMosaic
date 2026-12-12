"""
Total Perimeter score (lower = better).

The objective is the sum of every district's perimeter. Each district's
perimeter is the same quantity Polsby-Popper rebuilds:

    perimeter_d = exterior_d + shared boundary on edges cut by district lines

Summed over districts, every exterior edge is counted exactly once whatever
the plan, and every cut shared edge is counted twice, once from each side:

    total = state exterior + 2 * sum(len_e for real shared edges e that are cut)

So only interior district lines vary, weighted by boundary length. The scorer
is that length-weighted cut-edge sum. Virtual bridge edges (island links) have
zero length, the same way Cut Edges leaves them out of its count.

Penalty: 100 * cut_length / reference_cut_length, where the reference is the
starting plan's interior line length (total - exterior = 2 * cut_length, so
the factor of two cancels). Weight 1 therefore starts near 100, which keeps
Guided cooling (initial temperature = factor * initial score) on its usual
scale. The reference is fixed when a run starts; Fine Tune and Start from Plan
start from their own plan, so they re-anchor to it.

Lengths come from the PPData cache built at load time (shared boundaries and
per-precinct exterior perimeters, in native CRS units). Nothing is recomputed
from geometry per proposal. ``PerimeterCache`` updates the cut length from
the edges incident to precincts that changed district, which is all a flip or
a ReCom move can affect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numba import njit

PENALTY_SCALE = 100.0


@dataclass(frozen=True)
class PerimeterData:
    """Per-edge lengths in GraphContext edge order, plus the fixed exterior."""
    edge_u: np.ndarray        # (m,) int32, GraphContext edge order
    edge_v: np.ndarray        # (m,) int32
    edge_len: np.ndarray      # (m,) float64; 0 for virtual bridges
    exterior: float           # state exterior perimeter, native CRS units
    inc_ptr: np.ndarray       # (n+1,) int64 CSR offsets: node -> incident edges
    inc_edge: np.ndarray      # (2m,) int32 incident edge ids
    units_to_km: Optional[float] = None   # None when the CRS is geographic

    def to_km(self, value: float) -> float:
        """Native units to km; native units unchanged when the CRS has none."""
        return value * self.units_to_km if self.units_to_km else value


def build_perimeter_data(pp_data, edge_u, edge_v, real_edge_mask=None,
                         units_to_km: Optional[float] = None) -> PerimeterData:
    """Align PPData's cached edge lengths with GraphContext's edge order.

    Both come from the same NetworkX traversal, so the arrays normally match
    index for index; when they do not, lengths are matched by endpoint pair.
    """
    edge_u = np.ascontiguousarray(edge_u, dtype=np.int32)
    edge_v = np.ascontiguousarray(edge_v, dtype=np.int32)
    m = len(edge_u)
    n = len(pp_data.areas)
    if (len(pp_data.edge_u) == m and np.array_equal(pp_data.edge_u, edge_u)
            and np.array_equal(pp_data.edge_v, edge_v)):
        lengths = np.asarray(pp_data.edge_len, dtype=np.float64).copy()
    else:
        lookup = {}
        for a, b, ln in zip(pp_data.edge_u.tolist(), pp_data.edge_v.tolist(),
                            pp_data.edge_len.tolist()):
            lookup[(min(a, b), max(a, b))] = ln
        lengths = np.array([lookup.get((min(a, b), max(a, b)), 0.0)
                            for a, b in zip(edge_u.tolist(), edge_v.tolist())],
                           dtype=np.float64)
    if real_edge_mask is not None and m:
        lengths[~np.asarray(real_edge_mask, dtype=bool)] = 0.0
    # CSR incidence: each edge listed under both of its endpoints.
    ends = np.concatenate((edge_u, edge_v)).astype(np.int64)
    ids = np.concatenate((np.arange(m), np.arange(m))).astype(np.int32)
    order = np.argsort(ends, kind="stable")
    counts = np.bincount(ends, minlength=n) if m else np.zeros(n, dtype=np.int64)
    inc_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=inc_ptr[1:])
    return PerimeterData(
        edge_u=edge_u, edge_v=edge_v, edge_len=lengths,
        exterior=float(np.sum(pp_data.ext_perimeters, dtype=np.float64)),
        inc_ptr=inc_ptr, inc_edge=ids[order], units_to_km=units_to_km)


def crs_units_to_km(crs) -> Optional[float]:
    """Kilometres per native unit for a projected CRS; None if geographic."""
    if crs is None or getattr(crs, "is_geographic", False):
        return None
    try:
        return float(crs.axis_info[0].unit_conversion_factor) / 1000.0
    except Exception:
        return None


# ── Numba kernels ─────────────────────────────────────────────────────────────

@njit(cache=True)
def _cut_length_full(assignment, edge_u, edge_v, edge_len):
    total = 0.0
    for e in range(edge_u.shape[0]):
        if assignment[edge_u[e]] != assignment[edge_v[e]]:
            total += edge_len[e]
    return total


@njit(cache=True)
def _cut_length_delta(old, new, edge_u, edge_v, edge_len, inc_ptr, inc_edge):
    """Change in cut length from precincts whose district changed.

    Each affected edge is visited once: from its changed endpoint, or, when
    both endpoints changed, from the lower-numbered one.
    """
    n = old.shape[0]
    delta = 0.0
    for i in range(n):
        if old[i] == new[i]:
            continue
        for k in range(inc_ptr[i], inc_ptr[i + 1]):
            e = inc_edge[k]
            j = edge_v[e] if edge_u[e] == i else edge_u[e]
            if old[j] != new[j] and j < i:
                continue
            was = old[i] != old[j]
            now = new[i] != new[j]
            if was != now:
                if now:
                    delta += edge_len[e]
                else:
                    delta -= edge_len[e]
    return delta


@njit(cache=True)
def _per_district(assignment, ext_perimeters, edge_u, edge_v, edge_len, n_districts):
    out = np.zeros(n_districts)
    for i in range(assignment.shape[0]):
        out[assignment[i]] += ext_perimeters[i]
    for e in range(edge_u.shape[0]):
        du = assignment[edge_u[e]]
        dv = assignment[edge_v[e]]
        if du != dv:
            out[du] += edge_len[e]
            out[dv] += edge_len[e]
    return out


# ── Public functions ──────────────────────────────────────────────────────────

def cut_length(assignment: np.ndarray, data: PerimeterData) -> float:
    """Total length of real shared boundary cut by district lines."""
    return float(_cut_length_full(assignment, data.edge_u, data.edge_v, data.edge_len))


def cut_length_from_indices(cut_edge_indices: np.ndarray, data: PerimeterData) -> float:
    """The same sum, from a cut-edge index list the runner already holds."""
    if len(cut_edge_indices) == 0:
        return 0.0
    return float(data.edge_len[cut_edge_indices].sum())


def total_perimeter(cut_len: float, data: PerimeterData) -> float:
    """Sum of district perimeters, native CRS units."""
    return data.exterior + 2.0 * cut_len


def perimeter_penalty(cut_len: float, reference_cut_len: Optional[float]) -> float:
    """100 * (total - exterior) / (same for the starting plan)."""
    if reference_cut_len is None:
        return PENALTY_SCALE if cut_len > 0.0 else 0.0
    if reference_cut_len <= 0.0:
        return 0.0
    return PENALTY_SCALE * cut_len / reference_cut_len


def perimeter_per_district(assignment: np.ndarray, pp_data, n_districts: int,
                           data: Optional[PerimeterData] = None) -> np.ndarray:
    """Each district's perimeter in native CRS units (Polsby-Popper's sum)."""
    eu = data.edge_u if data is not None else pp_data.edge_u
    ev = data.edge_v if data is not None else pp_data.edge_v
    ln = data.edge_len if data is not None else pp_data.edge_len
    return _per_district(np.asarray(assignment), pp_data.ext_perimeters,
                         eu, ev, ln, n_districts)


@dataclass(frozen=True, slots=True)
class PerimeterSnapshot:
    assignment: np.ndarray
    cut_length: float
    generation: int
    owner: object


class PerimeterCache:
    """Accepted cut length for one run; proposals adjust only changed edges.

    Same contract as CompactnessCache: assignment arrays are borrowed and not
    mutated, a proposal never touches the accepted state, and only a snapshot
    from the current generation can be accepted.
    """

    def __init__(self, assignment: np.ndarray, data: PerimeterData):
        self.data = data
        self.generation = 0
        self.owner = object()
        self.current = PerimeterSnapshot(assignment, cut_length(assignment, data),
                                         self.generation, self.owner)

    def propose(self, assignment: np.ndarray) -> PerimeterSnapshot:
        old = self.current
        if assignment.shape != old.assignment.shape:
            raise ValueError("Invalid perimeter assignment")
        d = self.data
        delta = _cut_length_delta(old.assignment, assignment, d.edge_u, d.edge_v,
                                  d.edge_len, d.inc_ptr, d.inc_edge)
        return PerimeterSnapshot(assignment, old.cut_length + delta,
                                 self.generation, self.owner)

    def accept(self, snapshot: PerimeterSnapshot) -> None:
        if snapshot.owner is not self.owner or snapshot.generation != self.generation:
            raise ValueError("Cannot accept a foreign or stale perimeter snapshot")
        self.current = snapshot
        self.generation += 1
