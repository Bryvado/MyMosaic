"""Initial partition generation via sequential balanced tree cuts."""

import logging
from typing import Callable

import igraph as ig
import networkx as nx
import numpy as np

from mosaic.recom.tree import find_balanced_cut_ig

log = logging.getLogger("mosaic")

_DISTRICT_TIMEOUT = 5.0
_MAX_RESTARTS = 10

# ── Keeping the remainder on track ───────────────────────────────────────────
# Carving one district at a time is a greedy procedure, and a greedy procedure
# with a tolerance spends it. Every cut is allowed to land anywhere inside
# ideal*(1 +/- t), so the population it leaves behind drifts; by the last cut
# the remaining pair's mean can be outside tolerance, and then no two-sided cut
# exists at all -- the tree search cannot find one however long it runs, which
# is what "District N-1/N timed out" was reporting. On the bundled North
# Carolina sample at 38 districts, six of eight seeds failed at 0.5% and all
# eight at 0.1%.
#
# So each cut is bounded twice: by its own tolerance, and by what leaves the
# remainder able to finish. If a cut of p is taken from a remaining population
# R with k districts still to place (counting this one), the mean the remainder
# must then hit is (R - p) / (k - 1), and holding that inside ideal*(1 +/- G*t)
# bounds p from both sides. G is the share of the cut's own tolerance the
# remainder is allowed to carry: at 1 the drift is merely bounded rather than
# corrected, and at 0 every cut would have to be exact. A half leaves each cut
# most of its freedom while halving the error it can pass on.
_REMAINDER_GUARD = 0.5

# ── Backtracking ─────────────────────────────────────────────────────────────
# A cut can still fail: the window above is never empty, but the graph may not
# offer a connected piece inside it, usually because the last few districts
# carved a shape the remainder cannot be cut out of. Undoing a few of them and
# drawing again is far cheaper than restarting the whole partition, which
# throws away every district that was fine.
_BACKTRACK_STEP = 3        # districts undone per backtrack
_MAX_BACKTRACKS = 8        # per attempt, before giving up and restarting


def _ramp_tolerance(k: int, num_districts: int, start: float, cap: float) -> float:
    """Return the configured harmonic ramp from ``start`` to ``cap``.

    For cut index ``k`` in ``[0, N-2]``, the formula is
    ``start + (cap-start) * 2k / ((N-2)(N-k))``. For at most two
    districts, the cap applies directly.

    Non-decreasing in ``k`` whenever ``start <= cap``, which is what the
    remainder window below relies on; callers clamp ``start`` to ``cap`` to
    guarantee it.
    """
    if num_districts <= 2:
        return cap
    return start + (cap - start) * 2 * k / ((num_districts - 2) * (num_districts - k))


def _cut_window(remaining_pop: float, districts_left: int, ideal_pop: float,
                tol: float, guard: float = _REMAINDER_GUARD) -> tuple[float, float]:
    """Population bounds for one cut: its own tolerance, and the remainder's.

    ``districts_left`` counts this district and every one after it. The first
    pair of bounds is the cut's own window, ``ideal*(1 +/- tol)``. The second
    is what leaves the remainder's mean inside ``ideal*(1 +/- guard*tol)``,
    rearranged for the cut's own population. The intersection is returned.

    It is never empty: ``remaining_pop / districts_left`` lies inside it. The
    first cut starts there exactly, and every cut inside its window leaves a
    remainder whose mean is within ``guard*tol`` of ideal -- which the next
    cut's window, at a tolerance the ramp never lowers, still contains.
    """
    k = districts_left
    rest = (k - 1) * ideal_pop
    lo = max(ideal_pop * (1.0 - tol), remaining_pop - rest * (1.0 + guard * tol))
    hi = min(ideal_pop * (1.0 + tol), remaining_pop - rest * (1.0 - guard * tol))
    return lo, hi


def _subgraph_ig(edges: np.ndarray, remaining: np.ndarray) -> ig.Graph:
    """igraph subgraph induced by the `remaining` mask (bool, per node).

    A vectorized mask keeps edges whose endpoints both remain. Nodes receive
    local indices in ascending original-node order; edges retain their input
    order. Edge order can affect seeded tree draws, so callers must supply a
    stable edge array for repeatable results.
    """
    node_list = np.flatnonzero(remaining)            # ascending original-node IDs
    local = np.full(len(remaining), -1, dtype=np.int64)
    local[node_list] = np.arange(len(node_list))
    keep = remaining[edges[:, 0]] & remaining[edges[:, 1]]
    g = ig.Graph(n=len(node_list), edges=local[edges[keep]].tolist())
    g.vs["name"] = node_list.tolist()
    return g


def create_initial_partition(
    graph: nx.Graph,
    populations: np.ndarray,
    num_districts: int,
    tolerance: float,
    tolerance_start: float = 0.005,
    seed: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray | None:
    """
    Create an initial district assignment by sequentially carving one district
    at a time from the remaining precinct graph.

    Args:
        graph: Precinct adjacency graph. Nodes should be 0..N-1.
        populations: Population array indexed by node ID
        num_districts: Number of districts to create
        tolerance: Population deviation cap (e.g., 0.05 for 5%)
        tolerance_start: Starting tolerance for the harmonic ramp (default 0.5%).
            Cuts begin here and ramp to `tolerance` at the final cut. Clamped
            to `tolerance`, so a tighter limit than the default start is never
            exceeded by an early district.
        seed: Optional seed for NumPy draws made while partitioning.
        on_progress: Callback(district_num, num_districts) for progress updates
        should_cancel: Optional callable; if it returns True partitioning stops
                       and None is returned immediately.

    Returns:
        Array of district assignments (0 to num_districts-1), or None if
        cancelled via should_cancel.
    """
    if seed is not None:
        np.random.seed(seed)
        # Partitioning uses NumPy randomness. The run-level acceptance code
        # separately seeds Python's random module.

    for restart in range(_MAX_RESTARTS):
        if should_cancel and should_cancel():
            return None
        result = _try_partition(
            graph, populations, num_districts, tolerance, tolerance_start,
            on_progress, should_cancel
        )
        if result is not None:
            return result
        if should_cancel and should_cancel():
            return None
        log.warning(f"Partition attempt {restart + 1} timed out, restarting...")

    raise RuntimeError(
        f"Could not create partition after {_MAX_RESTARTS} attempts. "
        f"Try relaxing the population tolerance."
    )


def _try_partition(
    graph: nx.Graph,
    populations: np.ndarray,
    num_districts: int,
    tolerance: float,
    tolerance_start: float,
    on_progress: Callable[[int, int], None] | None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray | None:
    """
    Attempt a sequential partition. Return None when a cut finds no result
    before its attempt or time limit and the backtracks are used up.

    Districts 0 through N-3 use one_sided=True, so only the carved district
    must be within its window; that window is its own ramped tolerance
    intersected with what keeps the remainder on track (see `_cut_window`).
    The final cut creates districts N-2 and N-1 with one_sided=False at the
    plain ideal window, requiring both to be valid -- which the windows before
    it are what make possible.

    Tolerance is ramped harmonically from tolerance_start to tolerance, with
    both ends clamped to tolerance so no district is ever carved looser than
    the caller's limit.
    """
    n = graph.number_of_nodes()
    total_pop = populations.sum()
    ideal_pop = total_pop / num_districts
    # A start above the cap would carve the early districts outside the
    # caller's own limit, which is never what a tolerance means.
    ramp_start = min(tolerance_start, tolerance)

    assignment = np.full(n, -1, dtype=np.int32)
    remaining = np.ones(n, dtype=bool)
    edges = np.array(list(graph.edges()), dtype=np.int64).reshape(-1, 2)
    # One entry per carved district, so a backtrack can put its nodes back.
    carved_history: list[np.ndarray] = []
    backtracks = 0

    district = 0
    while district < num_districts - 1:
        # Final cut is two-sided, so both remaining districts land in tolerance.
        is_last_cut = (district == num_districts - 2)

        ig_sub = _subgraph_ig(edges, remaining)
        tol = min(_ramp_tolerance(district, num_districts, ramp_start, tolerance),
                  tolerance)
        if is_last_cut:
            # Nothing is left to keep on track: the two pieces are the
            # remainder, and both are checked against ideal directly.
            target, cut_tol = ideal_pop, tol
        else:
            lo, hi = _cut_window(float(populations[remaining].sum()),
                                 num_districts - district, ideal_pop, tol)
            # find_balanced_cut_ig takes a centre and a fraction and rebuilds
            # target*(1 -/+ tolerance), so this reproduces [lo, hi] exactly.
            target = (lo + hi) / 2.0
            cut_tol = (hi - lo) / (lo + hi) if hi > lo else 0.0

        carved = find_balanced_cut_ig(
            ig_sub,
            populations,
            target,
            cut_tol,
            max_attempts=10000,
            one_sided=not is_last_cut,
            timeout=_DISTRICT_TIMEOUT,
        )

        if carved is None:
            # Checked here as well as after a cut: a run of backtracks is
            # several cuts' worth of work, and Stop during partitioning has
            # to land inside it rather than after it.
            if should_cancel and should_cancel():
                return None
            undo = min(_BACKTRACK_STEP, district)
            if undo and backtracks < _MAX_BACKTRACKS:
                # The window is never empty, so a failure here is about the
                # shape of what is left, not its population. Put the last few
                # districts back and draw them again.
                backtracks += 1
                for _ in range(undo):
                    nodes = carved_history.pop()
                    assignment[nodes] = -1
                    remaining[nodes] = True
                district -= undo
                log.info(
                    f"District {district + undo + 1}/{num_districts} found no "
                    f"cut; backtracking {undo} to district {district + 1} "
                    f"(backtrack {backtracks}/{_MAX_BACKTRACKS})"
                )
                if on_progress:
                    on_progress(district, num_districts)
                continue
            log.warning(
                f"District {district + 1}/{num_districts} timed out "
                f"({int(remaining.sum())} nodes remaining, "
                f"{backtracks} backtracks used)"
            )
            return None

        if should_cancel and should_cancel():
            return None

        nodes = np.asarray(carved, dtype=np.int64)
        assignment[nodes] = district
        remaining[nodes] = False
        carved_history.append(nodes)

        district += 1
        if on_progress:
            on_progress(district, num_districts)

    # Assign all remaining nodes to the last district
    assignment[remaining] = num_districts - 1

    if on_progress:
        on_progress(num_districts, num_districts)

    return assignment
