"""The starting-partition builder: can it finish, and inside the tolerance?

Carving one district at a time is greedy, and a greedy procedure with a
tolerance spends it. Every cut used to be free to land anywhere inside
ideal*(1 +/- t), so the population it left behind drifted; by the last cut the
remaining pair's mean could sit outside tolerance, and then no two-sided cut
exists at all -- the tree search cannot find one however long it runs, which
is what "District N-1/N timed out" was reporting. On the bundled North
Carolina sample at 38 districts that was most seeds at 0.5% and all of them
at 0.1%.

Every cut but the last now takes the intersection of its own window with the
one that keeps the remainder on track, so these run the real builder on the
real sample at the district count that used to fail.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from mosaic.recom import create_initial_partition
from mosaic.recom.partition import (
    _BACKTRACK_STEP,
    _MAX_BACKTRACKS,
    _REMAINDER_GUARD,
    _cut_window,
    _ramp_tolerance,
)

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"

# 38 districts is where the sample ran out of room: enough cuts for the drift
# to accumulate, on a map whose 2,666 precincts leave the last pair little
# slack to absorb it.
K = 38
SEEDS = tuple(range(1, 11))
# The default ramp start is 0.5%, so the last two are also the case where the
# caller's limit is tighter than the start the ramp wanted to use.
TOLERANCES = (0.05, 0.005, 0.0025)


@pytest.fixture(scope="module")
def nc():
    """(graph, populations) for the bundled sample. Built once: the adjacency
    graph is the expensive part, and none of these tests mutates it."""
    pytest.importorskip("geopandas")
    import geopandas as gpd

    from mosaic.graph import build_adjacency_graph
    from mosaic.io.inspect import inspect_shapefile

    inspection = inspect_shapefile(str(SHAPEFILE))
    gdf = gpd.read_file(SHAPEFILE)
    populations = gdf[inspection.hint_pop_col].to_numpy(dtype=np.float64)
    return build_adjacency_graph(gdf), populations


def _deviations(assignment, populations, num_districts) -> np.ndarray:
    """|district population - ideal| / ideal, per district."""
    ideal = populations.sum() / num_districts
    sizes = np.bincount(assignment, weights=populations,
                        minlength=num_districts)
    return np.abs(sizes - ideal) / ideal


# ── The window ───────────────────────────────────────────────────────────────
# Fast, and they are what makes the rest of the file possible: if the window
# could be empty, a cut would be asked for something that does not exist.

@pytest.mark.parametrize("num_districts", [2, 3, 8, 38, 120])
@pytest.mark.parametrize("tolerance", [0.05, 0.005, 0.0025, 0.001])
def test_the_window_holds_whatever_the_cuts_do(num_districts, tolerance):
    """Walked over a whole partition with every cut taken at the extreme end
    of its window -- the worst a greedy carve can do -- the next window is
    still non-empty, still inside the caller's tolerance, and still contains
    the remainder's own mean."""
    ramp_start = min(0.005, tolerance)
    ideal = 1.0
    remaining = float(num_districts)      # one unit of population per district
    for cut in range(num_districts - 1):
        tol = min(_ramp_tolerance(cut, num_districts, ramp_start, tolerance),
                  tolerance)
        assert tol <= tolerance + 1e-15
        left = num_districts - cut
        if left == 2:
            # The last cut is two-sided at ideal, so what matters is that the
            # pair it splits is itself on track.
            assert abs(remaining / 2.0 - ideal) <= _REMAINDER_GUARD * tol + 1e-12
            break
        lo, hi = _cut_window(remaining, left, ideal, tol)
        assert lo < hi
        assert lo >= ideal * (1.0 - tolerance) - 1e-15
        assert hi <= ideal * (1.0 + tolerance) + 1e-15
        # Never empty: the remainder's own mean is always a legal cut.
        assert lo <= remaining / left <= hi
        # Take the worst available cut, alternating ends.
        remaining -= hi if cut % 2 == 0 else lo


def test_the_window_is_the_pair_find_balanced_cut_rebuilds():
    """find_balanced_cut_ig takes a centre and a fraction and rebuilds
    target*(1 -/+ tolerance), so the pair the builder passes has to come back
    as the window exactly."""
    lo, hi = _cut_window(1000.0, 7, 100.0, 0.01)
    target = (lo + hi) / 2.0
    tol = (hi - lo) / (lo + hi)
    assert target * (1.0 - tol) == pytest.approx(lo, rel=1e-15)
    assert target * (1.0 + tol) == pytest.approx(hi, rel=1e-15)


def test_the_ramp_never_rises_above_the_callers_limit():
    """The window's induction needs a ramp that does not fall, and a caller
    whose limit is tighter than the ramp's start needs it not to rise above
    that either."""
    for tolerance in TOLERANCES + (0.001,):
        ramp_start = min(0.005, tolerance)
        tols = [min(_ramp_tolerance(k, K, ramp_start, tolerance), tolerance)
                for k in range(K - 1)]
        assert all(a <= b + 1e-15 for a, b in zip(tols, tols[1:]))
        assert max(tols) <= tolerance + 1e-15


# ── The real sample ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("tolerance", TOLERANCES)
def test_every_district_is_inside_the_tolerance(nc, tolerance):
    """Ten seeds at 38 districts. Before the windows, 0.5% failed on most of
    them and raised after ten restarts."""
    graph, populations = nc
    worst = 0.0
    for seed in SEEDS:
        assignment = create_initial_partition(
            graph, populations, K, tolerance, seed=seed)
        assert assignment is not None, f"seed {seed} was cancelled"
        assert len(assignment) == graph.number_of_nodes()
        assert (assignment >= 0).all(), f"seed {seed} left a precinct unassigned"
        assert len(np.unique(assignment)) == K, f"seed {seed} lost a district"
        deviations = _deviations(assignment, populations, K)
        assert deviations.max() <= tolerance + 1e-9, (
            f"seed {seed}: worst district {deviations.max():.4%} "
            f"outside {tolerance:.4%}")
        worst = max(worst, deviations.max())
    # Not a vacuous pass: at these counts the cuts really do use their window.
    assert worst > 0.0


def test_the_remaining_pair_is_on_track_before_the_last_cut(nc, monkeypatch):
    """The failure this change is about. The last cut is two-sided at ideal,
    so it can only succeed if the pair it is splitting already averages close
    to ideal -- which is what every window before it is for."""
    from mosaic.recom import partition as P

    graph, populations = nc
    ideal = populations.sum() / K
    seen: list[float] = []
    real = P.find_balanced_cut_ig

    def spy(ig_sub, pops, *args, **kwargs):
        # The subgraph carries its original node ids, so its population is
        # exactly what is left to place.
        seen.append(float(pops[np.array(ig_sub.vs["name"])].sum()))
        return real(ig_sub, pops, *args, **kwargs)

    monkeypatch.setattr(P, "find_balanced_cut_ig", spy)
    for tolerance in (0.005, 0.0025):
        for seed in (1, 2, 3):
            seen.clear()
            assignment = create_initial_partition(
                graph, populations, K, tolerance, seed=seed)
            assert assignment is not None
            # The population standing before the last cut, which splits it in
            # two. Backtracks and restarts re-enter earlier cuts, so the last
            # call is the one that matters.
            pair_mean = seen[-1] / 2.0
            assert abs(pair_mean - ideal) / ideal <= tolerance / 2.0 + 1e-9, (
                f"tol {tolerance:.3%} seed {seed}: the last pair averaged "
                f"{(pair_mean - ideal) / ideal:+.4%} from ideal")


def test_a_tolerance_tighter_than_the_ramp_start_is_still_a_limit(nc):
    """The ramp starts at 0.5% by default. A caller asking for less than that
    used to get early districts carved looser than they asked for, because
    the ramp's start was never clamped to the cap."""
    graph, populations = nc
    tolerance = 0.0025                       # half the default ramp start
    for seed in (1, 2, 3, 4, 5):
        assignment = create_initial_partition(
            graph, populations, K, tolerance, seed=seed)
        assert assignment is not None
        deviations = _deviations(assignment, populations, K)
        assert deviations.max() <= tolerance + 1e-9, (
            f"seed {seed}: {deviations.max():.4%} outside {tolerance:.4%}")


def test_a_fixed_seed_gives_the_same_plan_twice(nc):
    """Seeded NumPy draws, so a replay of one seed is the same partition --
    which is what the Reproducibility note promises. (The plan a seed gives
    is not the one earlier versions gave: the windows changed what each cut
    accepts.)"""
    graph, populations = nc
    first = create_initial_partition(graph, populations, K, 0.005, seed=7)
    second = create_initial_partition(graph, populations, K, 0.005, seed=7)
    assert first is not None and second is not None
    assert np.array_equal(first, second)
    # ... and a different seed is a different plan, so the comparison means
    # something.
    other = create_initial_partition(graph, populations, K, 0.005, seed=8)
    assert not np.array_equal(first, other)


# ── Backtracking ─────────────────────────────────────────────────────────────

def test_a_failed_cut_backtracks_instead_of_restarting(nc, monkeypatch, caplog):
    """A window that is never empty does not make every graph cuttable: the
    last few districts can leave a shape the remainder cannot be cut out of.
    Undoing a few of them is cheaper than throwing away the whole partition,
    and it is routine, so it is logged at INFO."""
    from mosaic.recom import partition as P

    graph, populations = nc
    districts = 10                      # enough to backtrack from, quick to run
    failed_at: list[int] = []
    calls = {"n": 0}
    real = P.find_balanced_cut_ig

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 6 and not failed_at:
            failed_at.append(calls["n"])
            return None                 # the sixth cut finds nothing, once
        return real(*args, **kwargs)

    monkeypatch.setattr(P, "find_balanced_cut_ig", flaky)
    progress: list[int] = []
    with caplog.at_level(logging.INFO, logger="mosaic"):
        assignment = create_initial_partition(
            graph, populations, districts, 0.05, seed=3,
            on_progress=lambda done, total: progress.append(done))

    assert failed_at, "the cut was never made to fail"
    assert assignment is not None
    assert len(np.unique(assignment)) == districts
    assert _deviations(assignment, populations, districts).max() <= 0.05 + 1e-9

    records = [r for r in caplog.records if "backtracking" in r.message]
    assert records, "the backtrack was not logged"
    assert all(r.levelno == logging.INFO for r in records)
    # Not a restart: nothing was thrown away and nothing warned.
    assert not [r for r in caplog.records if "restarting" in r.message]

    # Progress steps back when the district index does, and never overshoots.
    assert max(progress) == districts
    assert min(progress) >= 0
    assert any(b < a for a, b in zip(progress, progress[1:])), progress
    assert progress[-1] == districts


def test_the_backtracks_run_out_and_the_attempt_restarts(nc, monkeypatch,
                                                         caplog):
    """A cut that cannot be made however often it is retried must still give
    up: the backtracks are capped per attempt, so a hopeless partition
    restarts rather than looping.

    The last cut is refused, which is the shape of the original bug -- every
    district before it carves fine and the two-sided cut at the end finds
    nothing -- so each backtrack redraws the districts behind it and comes
    back to the same wall."""
    from mosaic.recom import partition as P

    graph, populations = nc
    districts = 6
    real = P.find_balanced_cut_ig

    def refuses_the_last_cut(*args, **kwargs):
        if kwargs.get("one_sided") is False:
            return None
        return real(*args, **kwargs)

    monkeypatch.setattr(P, "find_balanced_cut_ig", refuses_the_last_cut)
    monkeypatch.setattr(P, "_MAX_RESTARTS", 1)
    with caplog.at_level(logging.INFO, logger="mosaic"):
        with pytest.raises(RuntimeError, match="Could not create partition"):
            create_initial_partition(graph, populations, districts, 0.05,
                                     seed=1)

    backtracks = [r for r in caplog.records if "backtracking" in r.message]
    assert len(backtracks) == _MAX_BACKTRACKS
    assert all(r.levelno == logging.INFO for r in backtracks)
    assert all(f"/{_MAX_BACKTRACKS}" in r.message for r in backtracks)
    # Each one undoes the whole step, since there is room behind it to undo.
    assert all(f"backtracking {_BACKTRACK_STEP} " in r.message
               for r in backtracks)
    # The give-up keeps its warning: running out of backtracks is not routine.
    assert [r for r in caplog.records
            if r.levelno == logging.WARNING and "timed out" in r.message]


def test_backtracking_cannot_undo_more_than_was_carved(nc, monkeypatch):
    """The first cut has nothing behind it, so a failure there is a restart
    and not an attempt to unwind past the start."""
    from mosaic.recom import partition as P

    graph, populations = nc
    monkeypatch.setattr(P, "find_balanced_cut_ig",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(P, "_MAX_RESTARTS", 1)
    with pytest.raises(RuntimeError, match="Could not create partition"):
        create_initial_partition(graph, populations, 4, 0.05, seed=1)
    assert _BACKTRACK_STEP >= 1
