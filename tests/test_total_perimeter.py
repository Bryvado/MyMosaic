"""Total Perimeter: the length-weighted cut-edge sum against real geometry,
and the incremental cache against a full recompute.

Runs on the bundled North Carolina sample. Its CRS is geographic, so lengths
are in degrees; the identity being tested holds in any units.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.scoring import score_plan
from mosaic.scoring.score import ScoreConfig
from mosaic.scoring.total_perimeter import (
    PerimeterCache,
    cut_length,
    cut_length_from_indices,
    perimeter_penalty,
    perimeter_per_district,
    total_perimeter,
)

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"
K = 8
TOL = 0.05
SEED = 7


@pytest.fixture(scope="module")
def runner():
    pytest.importorskip("geopandas")
    from mosaic.gui.runner import AlgorithmRunner
    from mosaic.gui.state import SharedState
    from mosaic.io.inspect import ShapefileConfig, inspect_shapefile

    state = SharedState()
    algo = AlgorithmRunner(state)
    inspection = inspect_shapefile(str(SHAPEFILE))
    config = ShapefileConfig(
        pop_col=inspection.hint_pop_col, id_col=inspection.hint_id_col,
        county_col=inspection.hint_county_col, elections=[], demographics={})
    assert algo.complete_load(inspection, config), state.error_message
    return algo


@pytest.fixture(scope="module")
def plan(runner):
    from mosaic.recom.partition import create_initial_partition

    assignment = create_initial_partition(
        runner.graph, runner.populations, K, TOL, seed=SEED)
    assert assignment is not None
    return np.asarray(assignment, dtype=np.int32)


def test_geographic_crs_is_flagged_at_load(runner):
    assert runner.gdf.crs.is_geographic
    assert "projected CRS" in runner.crs_warning
    assert runner.perimeter_data.units_to_km is None
    assert "projected CRS" in runner.state.status_message


def test_virtual_bridges_have_zero_length(runner):
    data = runner.perimeter_data
    virtual = ~runner.graph_ctx.real_edge_mask
    assert np.all(data.edge_len[virtual] == 0.0)


def test_total_matches_dissolved_geometry(runner, plan):
    """Sum of perimeters of the plan's districts dissolved with shapely."""
    from shapely import union_all

    gdf = runner.gdf
    geoms = gdf.geometry.to_numpy()
    dissolved = np.array([union_all(geoms[plan == d]).length for d in range(K)])

    data = runner.perimeter_data
    total = total_perimeter(cut_length(plan, data), data)
    assert total == pytest.approx(dissolved.sum(), rel=1e-9)

    per = perimeter_per_district(plan, runner.pp_data, K, data)
    assert per.sum() == pytest.approx(total, rel=1e-9)
    np.testing.assert_allclose(per, dissolved, rtol=1e-9)


def test_cut_index_path_matches_full_sum(runner, plan):
    data = runner.perimeter_data
    cuts = runner.graph_ctx.compute_cut_edges(plan)
    assert cut_length_from_indices(cuts, data) == pytest.approx(
        cut_length(plan, data), rel=1e-12)


def test_penalty_starts_at_one_hundred(runner, plan):
    skw = runner.score_kwargs(K, TOL, ScoreConfig())
    ref = cut_length(plan, runner.perimeter_data)
    cfg = ScoreConfig(weight_cut_edges=0.0, weight_total_perimeter=1.0)
    ps = score_plan(runner.graph_ctx.compute_cut_edges(plan), cfg,
                    assignment=plan, perimeter_ref=ref, **skw)
    assert ps.total_perimeter_penalty == pytest.approx(100.0)
    assert ps.total == pytest.approx(100.0)
    # Geographic map: the measurement stays in native units.
    assert ps.total_perimeter == pytest.approx(
        total_perimeter(ref, runner.perimeter_data))
    assert perimeter_penalty(ref / 2.0, ref) == pytest.approx(50.0)


def test_incremental_matches_full_recompute(runner, plan):
    """A few thousand flips and ReCom moves, accepted or rejected at random."""
    from mosaic.recom.flip import flip_step_ig
    from mosaic.recom.recombination import recom_step_ig

    ctx = runner.graph_ctx
    data = runner.perimeter_data
    pops = runner.populations
    ideal = float(pops.sum()) / K
    np.random.seed(11)
    rng = np.random.default_rng(11)

    assignment = plan.copy()
    cuts = ctx.compute_cut_edges(assignment)
    cache = PerimeterCache(assignment, data)
    moves = checked = 0
    for step in range(3000):
        if step % 10 == 0:
            new, valid, new_cuts = recom_step_ig(ctx, assignment, pops, ideal, TOL, cuts)
        else:
            new, valid, new_cuts = flip_step_ig(ctx, assignment, pops, ideal, TOL, cuts)
        if not valid:
            continue
        moves += 1
        proposal = cache.propose(new)
        full = cut_length(new, data)
        assert proposal.cut_length == pytest.approx(full, rel=1e-9, abs=1e-9)
        checked += 1
        if rng.random() < 0.7:
            cache.accept(proposal)
            assignment, cuts = new, new_cuts
        # The accepted value never drifts from the accepted plan.
        assert cache.current.cut_length == pytest.approx(
            cut_length(assignment, data), rel=1e-9, abs=1e-9)
    assert checked > 2000


def test_stale_snapshot_is_refused(runner, plan):
    cache = PerimeterCache(plan, runner.perimeter_data)
    snap = cache.propose(plan.copy())
    cache.accept(snap)
    with pytest.raises(ValueError):
        cache.accept(snap)


def test_run_anchors_reference_and_reweight_keeps_it(runner, plan):
    """Run start anchors on its plan; a reweight reuses the stored value."""
    runner.state.update(num_districts=K, pop_tolerance=TOL,
                        tolerance_ratchet_mode="off")
    cfg = ScoreConfig(weight_total_perimeter=1.0)
    skw, caches = runner._prepare_scoring(cfg, plan)
    ref = runner._perimeter_ref
    assert ref == pytest.approx(cut_length(plan, runner.perimeter_data))
    assert skw["perimeter_ref"] == ref
    assert caches is not None and caches.perimeter is not None

    other = plan.copy()
    other[plan == 0] = 1
    other[plan == 1] = 0      # same lines, labels swapped: same cut length
    skw2, _ = runner._prepare_scoring(cfg, other, perimeter_ref=ref)
    assert skw2["perimeter_ref"] == ref


def test_km_conversion_follows_the_crs():
    from pyproj import CRS

    from mosaic.scoring.total_perimeter import crs_units_to_km

    assert crs_units_to_km(CRS.from_epsg(4269)) is None          # degrees
    assert crs_units_to_km(CRS.from_epsg(32119)) == pytest.approx(0.001)   # metres
    assert crs_units_to_km(CRS.from_epsg(2264)) == pytest.approx(
        0.3048006096 / 1000.0)                                  # US survey feet


def test_save_metrics_writes_perimeter_km(runner, plan, tmp_path):
    import csv

    from mosaic.io.export import save_metrics

    out = tmp_path / "metrics.csv"
    save_metrics(plan, out, populations=runner.populations,
                 ideal_pop=float(runner.populations.sum()) / K,
                 pp_data=runner.pp_data, perimeter_units_to_km=0.001)
    rows = list(csv.DictReader(out.open()))
    per = perimeter_per_district(plan, runner.pp_data, K, runner.perimeter_data)
    for d, row in enumerate(rows):
        assert float(row["perimeter_km"]) == pytest.approx(per[d] * 0.001, abs=1e-4)

    save_metrics(plan, out, populations=runner.populations,
                 ideal_pop=float(runner.populations.sum()) / K,
                 pp_data=runner.pp_data)
    assert "perimeter_km" not in next(csv.DictReader(out.open()))


def test_batch_summary_reports_total_perimeter(runner, plan):
    from mosaic.ensemble import _measure_config, summary_columns, summary_values

    have = {"compactness": True, "county": True, "elections": False,
            "demographics": False, "reference": False}
    assert "total_perimeter_km" in summary_columns(have)
    cfg = _measure_config(ScoreConfig(), have)
    ps = score_plan(runner.graph_ctx.compute_cut_edges(plan), cfg, assignment=plan,
                    **runner.score_kwargs(K, TOL, cfg))
    data = runner.perimeter_data
    assert summary_values(ps)["total_perimeter_km"] == pytest.approx(
        total_perimeter(cut_length(plan, data), data))
