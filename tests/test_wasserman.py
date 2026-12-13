"""Wasserman county rule: total splits against k - 1, whole-district shortfall."""

from __future__ import annotations

import numpy as np
import pytest

from mosaic.scoring import score_plan
from mosaic.scoring.county_splits import wasserman_counts
from mosaic.scoring.precompute import precompute_county_data
from mosaic.scoring.score import ScoreConfig

# County 0: precincts 0-3, 400 people. County 1: precincts 4-6, 200 people
# (precinct 6 is empty). Three districts, ideal 200: county 0 requires two
# whole districts, county 1 one.
COUNTIES = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
POPS = np.array([100, 100, 100, 100, 100, 100, 0], dtype=np.int64)
K = 3
IDEAL = 200.0

# A: d0 = {0,1} whole in c0; d1 = {2,4} and d2 = {3,5,6} straddle.
#    c0 touches 3 districts (2 splits), c1 touches 2 (1 split): 3 splits,
#    cap 2, excess 1. Whole: c0 1 of 2, c1 0 of 1 -> shortfall 2.
PLAN_A = np.array([0, 0, 1, 2, 1, 2, 2], dtype=np.int32)
# B: d0 = {0,1}, d1 = {2,3}, d2 = {4,5,6}: 1 split, all three whole.
PLAN_B = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
# C: as B, but the empty precinct 6 sits in d0. Population touches do not
#    change, but d0 is no longer entirely inside county 0.
PLAN_C = np.array([0, 0, 1, 1, 2, 2, 0], dtype=np.int32)


@pytest.mark.parametrize("plan, total, excess, shortfall, whole", [
    (PLAN_A, 3, 1, 2, 1),
    (PLAN_B, 1, 0, 0, 3),
    (PLAN_C, 1, 0, 1, 2),
])
def test_counts(plan, total, excess, shortfall, whole):
    got = wasserman_counts(plan, COUNTIES, POPS, IDEAL, K)
    assert got == (total, K - 1, excess, shortfall, whole)


def test_counts_with_precomputed_requirements():
    data = precompute_county_data(COUNTIES, POPS, IDEAL, 0.05)
    assert data.required.tolist() == [2, 1]
    got = wasserman_counts(PLAN_A, COUNTIES, POPS, IDEAL, K, required=data.required)
    assert got[2:4] == (1, 2)


def test_score_plan_units_and_separate_weights():
    data = precompute_county_data(COUNTIES, POPS, IDEAL, 0.05)
    cfg = ScoreConfig(weight_cut_edges=0.0, weight_wasserman_splits=1.0,
                      weight_wasserman_shortfall=3.0)
    ps = score_plan(np.empty(0, dtype=np.int64), cfg, assignment=PLAN_A,
                    county_ids=COUNTIES, populations=POPS, ideal_pop=IDEAL,
                    tolerance=0.05, county_data=data, n_districts=K)
    assert ps.wasserman_splits_score == 10.0
    assert ps.wasserman_shortfall_score == 20.0
    # Its own score: Classic Splitting is not touched.
    assert ps.county_excess_score == 0.0 and ps.county_unified_score == 0.0
    assert ps.total == pytest.approx(1.0 * 10.0 + 3.0 * 20.0)
    assert (ps.county_total_splits, ps.county_split_cap,
            ps.county_whole_shortfall) == (3, 2, 2)


def test_both_scores_together_add_up():
    data = precompute_county_data(COUNTIES, POPS, IDEAL, 0.05)
    cfg = ScoreConfig(weight_cut_edges=0.0, weight_county_excess=1.0,
                      weight_wasserman_splits=2.0)
    ps = score_plan(np.empty(0, dtype=np.int64), cfg, assignment=PLAN_A,
                    county_ids=COUNTIES, populations=POPS, ideal_pop=IDEAL,
                    tolerance=0.05, county_data=data, n_districts=K)
    assert ps.county_excess_splits == 2           # Classic, as before
    assert ps.total == pytest.approx(1.0 * 20.0 + 2.0 * 10.0)


def test_off_keeps_classic_splitting():
    data = precompute_county_data(COUNTIES, POPS, IDEAL, 0.05)
    cfg = ScoreConfig(weight_cut_edges=0.0, weight_county_excess=1.0)
    ps = score_plan(np.empty(0, dtype=np.int64), cfg, assignment=PLAN_A,
                    county_ids=COUNTIES, populations=POPS, ideal_pop=IDEAL,
                    tolerance=0.05, county_data=data, n_districts=K)
    # Classic: allowance ceil(400/200)=2 for c0 (touches 3 -> 1 excess),
    # ceil(200/200)=1 for c1 (touches 2 -> 1 excess).
    assert ps.county_excess_splits == 2
    assert ps.county_total_splits == 0
