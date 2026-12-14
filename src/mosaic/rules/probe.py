"""The move-scale probe: how far one proposal moves the scores a rule set
weighs against each other.

From a plan it samples valid proposals with the run's own move mix -- ReCom,
n=3 ReCom and single-unit flips, in the shares a run would draw them -- and
accepts none of them. For each it records the change in the Total Perimeter
penalty (100 = the probe's starting plan) and in county violation units
(Wasserman: excess splits plus the rule 3 shortfall; House: V), and with a
sub-unit column the change in rule 5 excess apart from them. The guided
settings read the 95th percentile of the first to set a county weight that
outweighs it, and the median of the change in the total to set the starting
temperature.

The flip share follows the run's flip-rate curve, at a run progress drawn
uniformly for each sample, so the mix is the run's mix averaged over the run.
The NumPy generator the moves draw from is saved and restored around the
probe, so probing does not change what an unseeded run does next.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from mosaic import county_rule as CR
from mosaic.recom.flip import flip_rate_curve, flip_step_ig
from mosaic.recom.recombination import recom_step_ig, recom_step_ig_n3
from mosaic.rules import HOUSE
from mosaic.rules.geography import ProbeSummary
from mosaic.scoring.county_splits import wasserman_counts
from mosaic.scoring.total_perimeter import cut_length

DEFAULT_SAMPLES = 500
FLIP_STEEPNESS = 9.5            # the run's own (mosaic.gui.runner)


def violation_counter(rule_set: str, county_ids, populations,
                      num_districts: int, ideal: float,
                      legal: float = CR.DEFAULT_LEGAL_VARIATION
                      ) -> Callable[[np.ndarray], int]:
    """A function plan -> violation units for the rule set, or one that
    always answers 0 when there is no county column."""
    if county_ids is None:
        return lambda _a: 0
    cid = np.asarray(county_ids)
    pops = np.asarray(populations, dtype=np.float64)
    if rule_set == HOUSE:
        def house(a):
            return int(CR.count_violations(a, cid, pops, num_districts, ideal,
                                           legal))
        return house
    n_counties = int(cid.max()) + 1
    cpops = np.bincount(cid, weights=pops, minlength=n_counties)
    required = np.floor(cpops / max(float(ideal), 1.0)).astype(np.int64)

    def wasserman(a):
        _t, _cap, excess, shortfall, _w = wasserman_counts(
            a, cid, pops, ideal, num_districts, required=required)
        return int(excess + shortfall)
    return wasserman


def subunit_counter(subunit_ids, populations, num_districts: int,
                    ideal: float, tolerance: float, county_ids=None):
    """A function plan -> rule 5 excess, or None without sub-units."""
    if subunit_ids is None:
        return None
    from mosaic.scoring.subunit_splits import build_subunit_data, subunit_counts
    data = build_subunit_data(subunit_ids, populations, ideal, tolerance,
                              county_ids=county_ids)
    if data is None:
        return None
    pops = np.asarray(populations, dtype=np.float64)
    return lambda a: subunit_counts(a, data, num_districts, pops).excess


def run_probe(ctx, assignment, populations, num_districts: int,
              tolerance: float, *, violations: Callable[[np.ndarray], int],
              subunits: Callable[[np.ndarray], int] | None = None,
              subunit_array=None, subunit_bias: float = 1.0,
              perimeter_data=None, county_ids=None, county_bias: float = 1.0,
              n3_probability: float = 0.25, flip_enabled: bool = True,
              flip_midpoint: float = 0.84, n_samples: int = DEFAULT_SAMPLES,
              max_attempts: int | None = None, seed: int = 1,
              start: str = "", should_cancel=None,
              on_progress=None) -> ProbeSummary:
    """Sample ``n_samples`` valid proposals from ``assignment``; accept none.

    Returns a ProbeSummary with the signed changes. Stops early, with what
    it has, after ``max_attempts`` proposals (valid or not) or when
    ``should_cancel()`` answers True.
    """
    base = np.asarray(assignment).astype(np.int32, copy=True)
    pops = np.asarray(populations)
    ideal = float(np.asarray(populations, dtype=np.float64).sum()) / num_districts
    cut_idx = ctx.compute_cut_edges(base)
    v0 = int(violations(base))
    s0 = int(subunits(base)) if subunits is not None else 0
    sub_arr = subunit_array if subunit_bias != 1.0 else None
    if perimeter_data is not None:
        ref = cut_length(base, perimeter_data)
    else:
        ref = 0.0
    limit = max_attempts if max_attempts is not None else 6 * int(n_samples)
    d_per: list[float] = []
    d_vio: list[float] = []
    d_sub: list[float] = []
    moves = {"recom2": 0, "recom3": 0, "flip": 0}
    attempts = 0
    state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        while len(d_per) < n_samples and attempts < limit:
            if should_cancel is not None and should_cancel():
                break
            attempts += 1
            u = np.random.random()
            flip_p = (flip_rate_curve(u, flip_midpoint, FLIP_STEEPNESS)
                      if flip_enabled else 0.0)
            if flip_enabled and np.random.random() < flip_p:
                kind = "flip"
                new, valid, _cuts = flip_step_ig(
                    ctx, base, pops, ideal, tolerance, cut_idx,
                    county_array=county_ids, county_bias=county_bias,
                    subunit_array=sub_arr, subunit_bias=subunit_bias)
            elif n3_probability > 0 and np.random.random() < n3_probability:
                kind = "recom3"
                new, valid, _cuts = recom_step_ig_n3(
                    ctx, base, pops, ideal, tolerance, cut_idx,
                    county_array=county_ids, county_bias=county_bias,
                    subunit_array=sub_arr, subunit_bias=subunit_bias)
            else:
                kind = "recom2"
                new, valid, _cuts = recom_step_ig(
                    ctx, base, pops, ideal, tolerance, cut_idx,
                    county_array=county_ids, county_bias=county_bias,
                    subunit_array=sub_arr, subunit_bias=subunit_bias)
            if not valid:
                continue
            moves[kind] += 1
            if perimeter_data is not None and ref > 0.0:
                d_per.append(100.0 * (cut_length(new, perimeter_data) - ref) / ref)
            else:
                d_per.append(0.0)
            d_vio.append(float(int(violations(new)) - v0))
            if subunits is not None:
                d_sub.append(float(int(subunits(new)) - s0))
            if on_progress is not None and len(d_per) % 50 == 0:
                on_progress(len(d_per), n_samples)
    finally:
        np.random.set_state(state)
    return ProbeSummary(n=len(d_per), attempts=attempts, start=start,
                        d_perimeter=tuple(d_per), d_violations=tuple(d_vio),
                        moves=moves, d_subunits=tuple(d_sub))


def summary_text(probe: ProbeSummary | None) -> str:
    """Two short lines on the probe, or why there is none."""
    if probe is None:
        return "No probe yet."
    if probe.n == 0:
        return (f"No valid proposal in {probe.attempts} tries from the "
                f"{probe.start or 'plan'}: the tolerance may be too tight "
                "for these units.")
    return (f"{probe.n} proposals from the {probe.start or 'plan'} "
            f"({probe.moves.get('recom2', 0)} ReCom, "
            f"{probe.moves.get('recom3', 0)} n=3, "
            f"{probe.moves.get('flip', 0)} flips), none accepted.\n"
            f"|change| in the Total Perimeter penalty: median "
            f"{probe.perimeter_median:.3g}, 95th percentile "
            f"{probe.perimeter_p95:.3g}. "
            f"|change| in county violations: median "
            f"{probe.violations_median:.3g}, 95th percentile "
            f"{probe.violations_p95:.3g}."
            + (f" |change| in rule 5 excess: median "
               f"{float(np.median(np.abs(probe.d_subunits))):.3g}, 95th "
               f"percentile "
               f"{float(np.percentile(np.abs(probe.d_subunits), 95)):.3g}."
               if probe.d_subunits else ""))


def finite(x: float, default: float) -> float:
    return x if isinstance(x, (int, float)) and math.isfinite(x) else default
