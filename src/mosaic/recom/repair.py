"""Repair moves for the Texas House county rule.

Ordinary ReCom reshapes two or three districts. A county the rule faults
usually needs more than that at once: an exact fit county crossed by three
districts (Harris, r = 24.35) is fixed only when every crossing district is
pulled fully in or out and the population they give up or take on ripples
through their neighbours, which no two- or three-district step can do within
the population limits. A repair is a proposal that re-draws every district
touching the target county -- and as many of their neighbours as it takes to
balance the population -- so that the county meets the rule.

The move, by the class of the target county c (``mosaic.county_rule``), with
I the ideal population and t the run's tolerance:

    Exact fit  S = the districts touching c. The part of S inside c is split
               into N whole districts (the smallest N in F the run tolerance
               can reach); the part outside, O, into round(pop(O) / I)
               districts. Each is a recursive spanning-tree bipartition, so
               every piece is contiguous and within t of I.
    Surplus    As above, except c gets floor(r) whole districts and what is
               left of it is one piece that must join exactly one outside
               district: O's spanning tree is built with that piece
               contracted to a single node, so no cut can divide it.
    Small      S = the districts touching c plus one outside neighbour of
               each, c is contracted to one node, and S is recombined into
               |S| districts, so c lands whole in one of them.

Before the outside part is split, S grows: while some component of O cannot
be divided into whole districts within t (its population over round(pop / I)
is not within t of I), the outside district sharing the most boundary with
it joins S, up to ``MAX_DISTRICTS`` districts. Each region gets
``TREE_ATTEMPTS`` spanning trees per piece before the attempt is given up.

The proposal keeps the district ids of S: the pieces inside c take the ids
of districts that were already wholly inside c first, and every other piece
takes the free id it overlaps most. It is then checked with the rule's own
tally: a repair that raises any other county's violations, or that does not
lower V at all, is given up. What survives is an ordinary proposal -- scored
and accepted or refused by the same annealing rule as any other, the rule's
penalty included. Nothing here forces acceptance.

Randomness comes from ``np.random`` like every other proposal, so a seeded
run is still replayable; with the rule off, or V = 0, nothing here draws a
number.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from mosaic import county_rule as CR
from mosaic.recom.tree import FbcScratch, find_balanced_cut_fast

MAX_DISTRICTS = 30          # the most districts one repair may re-draw
TREE_ATTEMPTS = 20          # spanning trees per piece before giving up
RATE_RAMP_START = 0.02      # p_repair as Ramp begins
DEFAULT_RATE = 0.25         # p_repair at Lock (CountyRuleConfig.repair_rate)
SLOW_MS = 50.0              # average ms per attempt above which p is lowered
RATE_CHECK_EVERY = 100      # attempts between checks of that average
WINDOW_ITERATIONS = 10_000  # the status line's "recent" repairs
# Cross-county edges weigh this much more in a repair's spanning trees, so
# the cuts fall along county lines where they can: a repair that re-draws a
# dozen districts over small counties would otherwise split them anew and
# be refused for raising their violations.
COUNTY_BIAS = 10.0
# How far the remainder of a region may drift from ideal per district while
# pieces are carved from it (see mosaic.recom.partition._cut_window).
_REMAINDER_GUARD = 0.5


# ── What a run caches ────────────────────────────────────────────────────────

class RepairContext:
    """Per-county precinct sets and internal adjacency, built once a run."""

    def __init__(self, ctx, county_ids, populations):
        self.ctx = ctx
        self.county_ids = np.ascontiguousarray(county_ids, dtype=np.int32)
        self.populations = np.ascontiguousarray(populations, dtype=np.float64)
        n_c = int(self.county_ids.max()) + 1 if len(self.county_ids) else 0
        self.n_counties = n_c
        order = np.argsort(self.county_ids, kind="stable").astype(np.int32)
        counts = np.bincount(self.county_ids, minlength=n_c)
        self._node_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._nodes = order
        eu, ev = ctx.edge_u, ctx.edge_v
        inside = np.flatnonzero(self.county_ids[eu] == self.county_ids[ev])
        by = np.argsort(self.county_ids[eu[inside]], kind="stable")
        inside = inside[by].astype(np.int32)
        ecounts = np.bincount(self.county_ids[eu[inside]], minlength=n_c)
        self._edge_ptr = np.concatenate([[0], np.cumsum(ecounts)]).astype(np.int64)
        self._edges = inside
        self.county_pops = np.bincount(self.county_ids, weights=self.populations,
                                       minlength=n_c)

    def nodes_of(self, c: int) -> np.ndarray:
        """The precincts of county c, ascending."""
        return self._nodes[self._node_ptr[c]:self._node_ptr[c + 1]]

    def internal_edges(self, c: int) -> tuple[np.ndarray, np.ndarray]:
        """Endpoints of the edges with both ends in county c."""
        idx = self._edges[self._edge_ptr[c]:self._edge_ptr[c + 1]]
        return self.ctx.edge_u[idx], self.ctx.edge_v[idx]


# ── Proposal rate and bookkeeping ────────────────────────────────────────────

class RepairRate:
    """p_repair through the run: 0 in Free, RATE_RAMP_START rising linearly
    to ``rate_lock`` across Ramp, ``rate_lock`` in Lock -- all scaled down
    when attempts average more than SLOW_MS."""

    def __init__(self, rate_lock: float = DEFAULT_RATE):
        self.rate_lock = min(1.0, max(0.0, float(rate_lock)))
        self.scale = 1.0
        self.attempts = 0
        self._ms = 0.0
        self._n = 0

    def probability(self, phase: str, iteration: int, ramp_iter: int,
                    lock_iter: int) -> float:
        if phase == CR.FREE or self.rate_lock <= 0.0:
            return 0.0
        if phase == CR.LOCK:
            return self.rate_lock * self.scale
        span = max(1, lock_iter - ramp_iter)
        frac = min(1.0, max(0.0, (iteration - ramp_iter) / span))
        start = min(RATE_RAMP_START, self.rate_lock)
        return (start + (self.rate_lock - start) * frac) * self.scale

    def observe(self, ms: float) -> str | None:
        """Note one attempt's cost. Every RATE_CHECK_EVERY attempts, lower
        the rate when the average is over SLOW_MS; returns the log line for
        that, else None."""
        self.attempts += 1
        self._ms += ms
        self._n += 1
        if self._n < RATE_CHECK_EVERY:
            return None
        mean = self._ms / self._n
        self._ms, self._n = 0.0, 0
        if mean <= SLOW_MS or self.scale <= 0.05:
            return None
        self.scale = max(0.05, self.scale * SLOW_MS / mean)
        return (f"County rule repairs averaged {mean:.1f} ms per attempt "
                f"over the last {RATE_CHECK_EVERY}; lowering the repair rate "
                f"to {self.rate_lock * self.scale:.3f} at Lock "
                f"(x{self.scale:.2f}).")


class RepairLog:
    """Repairs tried, valid and accepted over the last WINDOW_ITERATIONS."""

    def __init__(self, window: int = WINDOW_ITERATIONS):
        self.window = int(window)
        self._events: deque[list] = deque()    # [iteration, valid, accepted]
        self.tried = self.valid = self.accepted = 0

    def tried_at(self, iteration: int, valid: bool) -> None:
        self._events.append([iteration, bool(valid), False])
        self.tried += 1
        self.valid += int(valid)

    def accepted_at(self) -> None:
        """The last repair tried was accepted."""
        self._events[-1][2] = True
        self.accepted += 1

    def counts(self, iteration: int) -> tuple[int, int, int]:
        """(tried, valid, accepted) within the window ending at ``iteration``."""
        oldest = iteration - self.window
        while self._events and self._events[0][0] <= oldest:
            self._events.popleft()
        tried = len(self._events)
        valid = sum(1 for e in self._events if e[1])
        accepted = sum(1 for e in self._events if e[2])
        return tried, valid, accepted


# ── The move ─────────────────────────────────────────────────────────────────

def _carve(eu, ev, scratch, nodes, pops, ideal, tol, k, remainder, attempts,
           county=None):
    """Split ``nodes`` (ids in the space of eu/ev) into k contiguous pieces
    each within tol of ideal, by carving one at a time from a spanning tree
    of what is left. With ``remainder`` the leftover is returned as one more
    piece whose population is free (but it must have population); without
    it, the last piece is what is left and must fit. None when a piece
    cannot be found in ``attempts`` trees."""
    region = np.sort(np.asarray(nodes, dtype=np.int32))
    total = float(pops[region].sum())
    lo_all, hi_all = ideal * (1.0 - tol), ideal * (1.0 + tol)
    pieces = []
    for i in range(k):
        left = k - i                                # pieces still to carve
        if left == 1 and not remainder:
            if lo_all - 1e-9 <= total <= hi_all + 1e-9 and len(region):
                pieces.append(region)
                return pieces
            return None
        if remainder:
            lo = lo_all
            hi = min(hi_all, total - (left - 1) * lo_all)
        else:
            rest = (left - 1) * ideal
            lo = max(lo_all, total - rest * (1.0 + _REMAINDER_GUARD * tol))
            hi = min(hi_all, total - rest * (1.0 - _REMAINDER_GUARD * tol))
        if hi < lo:
            return None
        target = (lo + hi) / 2.0
        cut_tol = (hi - lo) / (lo + hi) if hi > lo else 0.0
        piece = find_balanced_cut_fast(
            eu, ev, scratch, region, pops, target, cut_tol,
            max_attempts=attempts, one_sided=True, _nodes_sorted=True,
            county_array=county,
            county_bias=COUNTY_BIAS if county is not None else 1.0)
        if piece is None:
            return None
        piece = np.sort(np.asarray(piece, dtype=np.int32))
        pieces.append(piece)
        keep = np.ones(len(region), dtype=bool)
        keep[np.searchsorted(region, piece)] = False
        region = region[keep]
        total -= float(pops[piece].sum())
    if remainder:
        if len(region) == 0 or not pops[region].sum() > 0.0:
            return None
        pieces.append(region)
    return pieces


class _Local:
    """A region of the parent graph as its own small graph, with one set of
    nodes optionally contracted to a single node (the last local id)."""

    def __init__(self, ctx, nodes, pops, contracted=None, county=None):
        nodes = np.sort(np.asarray(nodes, dtype=np.int32))
        n_total = len(ctx.edge_u) and int(max(ctx.edge_u.max(),
                                              ctx.edge_v.max())) + 1
        n_total = max(n_total, int(nodes.max()) + 1 if len(nodes) else 0,
                      len(pops))
        local = np.full(n_total, -1, dtype=np.int32)
        if contracted is not None and len(contracted):
            contracted = np.asarray(contracted, dtype=np.int32)
            free = nodes[~np.isin(nodes, contracted)]
            local[free] = np.arange(len(free), dtype=np.int32)
            local[contracted] = len(free)
            self.n = len(free) + 1
            self.pops = np.concatenate(
                [pops[free], [float(pops[contracted].sum())]])
            self.county = (None if county is None else np.concatenate(
                [county[free], [county.max() + 1]]).astype(np.int32))
        else:
            free = nodes
            local[free] = np.arange(len(free), dtype=np.int32)
            self.n = len(free)
            self.pops = pops[free].astype(np.float64)
            self.county = None if county is None else county[free]
        self.free = free
        self.contracted = contracted
        self.local = local
        eu, ev = ctx.edge_u, ctx.edge_v
        lu, lv = local[eu], local[ev]
        keep = (lu >= 0) & (lv >= 0) & (lu != lv)
        self.eu = np.ascontiguousarray(lu[keep])
        self.ev = np.ascontiguousarray(lv[keep])
        self.scratch = FbcScratch.allocate(self.n, len(self.eu))
        self.scratch.tree_mode = ctx.scratch.tree_mode

    def components(self):
        """Local node lists of the connected components."""
        if self.n == 0:
            return []
        m = coo_matrix((np.ones(len(self.eu)), (self.eu, self.ev)),
                       shape=(self.n, self.n))
        _k, labels = connected_components(m, directed=False)
        return [np.flatnonzero(labels == j) for j in range(labels.max() + 1)]

    def to_global(self, local_nodes) -> np.ndarray:
        local_nodes = np.asarray(local_nodes, dtype=np.int32)
        out = [self.free[local_nodes[local_nodes < len(self.free)]]]
        if self.contracted is not None and (local_nodes == len(self.free)).any():
            out.append(self.contracted)
        return np.concatenate(out).astype(np.int32)


def _district_pieces(local, ideal, tol, attempts):
    """Split every component of ``local`` into round(pop / I) pieces; the
    pieces as global node arrays, or None when a component cannot be
    divided (its mean is outside tol of I, or no tree manages it)."""
    out = []
    for comp in local.components():
        pop = float(local.pops[comp].sum())
        k = int(round(pop / ideal))
        if k < 1 or abs(pop / (k * ideal) - 1.0) > tol:
            return None
        pieces = _carve(local.eu, local.ev, local.scratch, comp, local.pops,
                        ideal, tol, k, False, attempts, local.county)
        if pieces is None:
            return None
        out.extend(local.to_global(p) for p in pieces)
    return out


def _infeasible_components(local, ideal, tol):
    """Local node lists of the components round(pop / I) cannot divide."""
    bad = []
    for comp in local.components():
        pop = float(local.pops[comp].sum())
        k = int(round(pop / ideal))
        if k < 1 or abs(pop / (k * ideal) - 1.0) > tol:
            bad.append(comp)
    return bad


def _grow(rc, assignment, S, c_nodes, contracted, ideal, tol, locked, grow):
    """The outside part of S (its precincts not in the county, plus the
    contracted piece if any) as a _Local, with S grown until every component
    of it can be divided into whole districts. Returns (local, S) or None
    (the cap, only locked neighbours, or nothing left to add)."""
    ctx = rc.ctx
    pops = rc.populations
    S = set(int(d) for d in S)
    while True:
        outside = np.flatnonzero(np.isin(assignment, list(S)))
        outside = outside[~np.isin(outside, c_nodes)]
        if contracted is not None:
            outside = np.concatenate([outside, contracted])
        local = _Local(ctx, outside.astype(np.int32), pops, contracted,
                       rc.county_ids)
        bad = _infeasible_components(local, ideal, tol)
        if not bad:
            return local, S
        if not grow or len(S) >= MAX_DISTRICTS:
            return None
        # Outside districts bordering a failing component, by shared edges.
        failing = np.zeros(ctx.n_nodes, dtype=bool)
        for comp in bad:
            failing[local.to_global(comp)] = True
        eu, ev = ctx.edge_u, ctx.edge_v
        in_S = np.isin(assignment, list(S))
        du, dv = assignment[eu], assignment[ev]
        a = failing[eu] & ~in_S[ev]
        b = failing[ev] & ~in_S[eu]
        candidates = np.concatenate([dv[a], du[b]])
        if len(candidates) == 0:
            return None
        counts = np.bincount(candidates)
        added = False
        for d in np.argsort(-counts, kind="stable"):
            if counts[d] == 0:
                break
            if int(d) in locked:
                continue
            S.add(int(d))
            added = True
            break
        if not added:
            return None


def _assign_ids(assignment, S, inside_pieces, inside_ids, other_pieces):
    """A new plan: every piece gets one id of S. Inside pieces take the ids
    of districts that were wholly inside the county first; every other
    piece the free id it overlaps most."""
    ids = sorted(int(d) for d in S)
    new = assignment.copy()
    free = list(ids)
    pieces = list(inside_pieces)
    chosen = []
    for piece in pieces:
        pick = None
        for d in inside_ids:
            if d in free:
                pick = d
                break
        if pick is None:
            overlap = [(int((assignment[piece] == d).sum()), -d) for d in free]
            pick = -max(overlap)[1]
        free.remove(pick)
        chosen.append((piece, pick))
    rest = list(other_pieces)
    # Largest pieces choose first, each taking the id it overlaps most.
    rest.sort(key=lambda p: -len(p))
    for piece in rest:
        overlap = [(int((assignment[piece] == d).sum()), -d) for d in free]
        pick = -max(overlap)[1]
        free.remove(pick)
        chosen.append((piece, pick))
    for piece, d in chosen:
        new[piece] = d
    return new


def _touching(rc, assignment, c):
    nodes = rc.nodes_of(c)
    populated = rc.populations[nodes] > 0.0
    return set(int(d) for d in np.unique(assignment[nodes[populated]])), nodes


def _repair_exact_or_surplus(rc, assignment, tally, c, ideal, tol, locked,
                             attempts, surplus, why=None):
    why = why if why is not None else {}
    S, c_nodes = _touching(rc, assignment, c)
    if not S or S & locked:
        why["locked"] = 1
        return None
    r = float(tally.ratio[c])
    if surplus:
        n_in = int(tally.need[c])
    else:
        fits = [n for n in CR.fits(r, tally.legal) if abs(r / n - 1.0) <= tol]
        if not fits:
            why["unreachable"] = 1          # the run tolerance cannot reach it
            return None
        n_in = fits[0]
    if n_in < 1:
        why["unreachable"] = 1
        return None
    eu_c, ev_c = rc.internal_edges(c)
    inner = _Local(rc.ctx, c_nodes, rc.populations)
    inner.eu, inner.ev = inner.local[eu_c], inner.local[ev_c]
    inner.scratch = FbcScratch.allocate(inner.n, len(inner.eu))
    inner.scratch.tree_mode = rc.ctx.scratch.tree_mode
    if len(inner.components()) != 1:
        why["county_disconnected"] = 1
        return None
    pieces = _carve(inner.eu, inner.ev, inner.scratch, np.arange(inner.n),
                    inner.pops, ideal, tol, n_in, surplus, attempts)
    if pieces is None:
        why["inside_carve"] = 1
        return None
    inside = [inner.to_global(p) for p in pieces[:n_in]]
    leftover = inner.to_global(pieces[n_in]) if surplus else None

    grown = _grow(rc, assignment, S, c_nodes, leftover, ideal, tol, locked,
                  grow=True)
    if grown is None:
        why["grow"] = 1
        return None
    local, S = grown
    if len(S) > MAX_DISTRICTS:
        why["grow"] = 1
        return None
    others = _district_pieces(local, ideal, tol, attempts) if local.n else []
    if others is None:
        why["outside_carve"] = 1
        return None
    if len(inside) + len(others) != len(S):
        why["count"] = 1
        return None
    # Districts already wholly inside c keep their ids for the inside pieces.
    inside_ids = [d for d in sorted(S)
                  if tally.district_counties[d] == 1
                  and tally.cells[c, d] > 0]
    return _assign_ids(assignment, S, inside, inside_ids, others)


def _repair_small(rc, assignment, tally, c, ideal, tol, locked, attempts,
                  why=None):
    why = why if why is not None else {}
    S, c_nodes = _touching(rc, assignment, c)
    if len(S) < 2 or S & locked:
        why["locked"] = 1
        return None
    ctx = rc.ctx
    eu, ev = ctx.edge_u, ctx.edge_v
    du, dv = assignment[eu], assignment[ev]
    # One outside neighbour per touching district: the one sharing the most
    # boundary with it, so the district can take or give population.
    grown = set(S)
    for d in sorted(S):
        a = (du == d) & ~np.isin(dv, list(S))
        b = (dv == d) & ~np.isin(du, list(S))
        candidates = np.concatenate([dv[a], du[b]])
        if len(candidates) == 0:
            continue
        counts = np.bincount(candidates)
        for e in np.argsort(-counts, kind="stable"):
            if counts[e] == 0:
                break
            if int(e) in grown or int(e) in locked:
                continue
            grown.add(int(e))
            break
    S = grown
    if len(S) > MAX_DISTRICTS:
        why["grow"] = 1
        return None
    region = np.flatnonzero(np.isin(assignment, list(S)))
    local = _Local(ctx, region, rc.populations, c_nodes, rc.county_ids)
    if len(local.components()) != 1:
        why["region_disconnected"] = 1
        return None
    if _infeasible_components(local, ideal, tol):
        why["infeasible"] = 1
        return None
    pieces = _district_pieces(local, ideal, tol, attempts)
    if pieces is None:
        why["outside_carve"] = 1
        return None
    if len(pieces) != len(S):
        why["count"] = 1
        return None
    return _assign_ids(assignment, S, [], [], pieces)


def propose_repair(rc: RepairContext, assignment, tally, ideal_pop: float,
                   tolerance: float, locked=(), attempts: int = TREE_ATTEMPTS,
                   _stats: dict | None = None):
    """One repair proposal for the plan ``assignment``, whose rule tally is
    ``tally`` (left as it was found). The target county is drawn with
    probability proportional to its violations. Returns the new plan, or
    None when the attempt is given up."""
    viol = np.asarray(tally.viol, dtype=np.float64)
    total = float(viol.sum())
    if not total > 0.0:
        return None
    c = int(np.random.choice(len(viol), p=viol / total))
    if _stats is not None:
        _stats["attempts"] = _stats.get("attempts", 0) + 1
        _stats["target"] = c
    locked = set(int(d) for d in locked)
    kind = int(tally.kind[c])
    why: dict = {}
    if kind == CR.SMALL:
        new = _repair_small(rc, assignment, tally, c, ideal_pop, tolerance,
                            locked, attempts, why)
    else:
        new = _repair_exact_or_surplus(
            rc, assignment, tally, c, ideal_pop, tolerance, locked, attempts,
            surplus=(kind == CR.SURPLUS), why=why)
    if new is None:
        if _stats is not None:
            for key in why:
                _stats[f"fail_{key}"] = _stats.get(f"fail_{key}", 0) + 1
        return None
    # Never at another county's expense, and never for nothing.
    before = tally.viol.copy()
    v0 = tally.V
    v1 = tally.move(assignment, new)
    raised = tally.viol > before
    raised[c] = False
    ok = v1 < v0 and not raised.any()
    tally.move(new, assignment)
    if not ok:
        if _stats is not None:
            _stats["refused"] = _stats.get("refused", 0) + 1
        return None
    if _stats is not None:
        _stats["valid"] = _stats.get("valid", 0) + 1
        _stats["V_drop"] = v0 - v1
    return new
