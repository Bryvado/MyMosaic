"""Guided settings: what the geography test suggests for a rule set.

Every value here is a suggestion the dialog shows, and every one is editable
before Apply. Weights are also given a strength on the Goals ladder (Off,
Light, Moderate, Strong, Very strong, Dominant) so they read the way the
Goals panel reads; the number stays beside the word.

Least perimeter (Wasserman):

* Population tolerance: the rule's hard limit, 0.1%. When the geography test
  finds the units coarse for that band (the median unit has more people than
  the band is wide) it suggests a staged start: begin at 0.5% and let the
  Tolerance Ratchet reach 0.1% by 70% of the run.
* Total Perimeter is the objective, at Very strong (its penalty is 100 on the
  starting plan, so the weight is the Goals budget over 100).
* Wasserman rules: one violation unit (10 penalty points) costs ``dominance``
  times the 95th-percentile change in the Total Perimeter contribution the
  probe measured. 5x reads as Dominant; the county rule is then effectively
  lexicographic. The ramp grows that weight from 20% to 100% over the first
  40% of the run so early search is not frozen.
* Rule 5 (sub-units, with a sub-unit column loaded): its own weight, a third
  of the county terms' (``RULE5_SHARE``), so with the same lexicographic
  scaling one unit of sub-unit excess costs a third of a county violation:
  counties come before cities when the two conflict, as the rules' order
  says. Adjustable.
* County-Edge Bias B = clamp(2 / cross_share, 2, 10), from the share of real
  unit edges that cross a county line. The Sub-unit-edge bias is worked out
  the same way from the share that cross a sub-unit line, and kept at or
  below the county bias.
* Iterations: 100 * sqrt(units * districts), rounded, within 5,000 and the
  run's limit. The boundary of k districts over n units is about
  4 * sqrt(n * k) units long; the late run polishes it unit by unit.
* Initial temperature: the probe's median |change in the total score| at the
  starting weights (with the ramp, the county weight starts at 20%), fixed
  rather than relative to the starting score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mosaic import goals as G
from mosaic.rules.geography import GeographyTest
from mosaic.scoring.county_splits import WASSERMAN_SCALE

# Total Perimeter's penalty on the starting plan, by construction.
TP_REFERENCE = 100.0
TP_STRENGTH = 80                     # Very strong
POPDEV_STRENGTH_STAGED = 20          # Light, when the start is staged
DOMINANCE_AT_DOMINANT = 5.0          # one violation = 5x the p95 move
STAGED_TOLERANCE = 0.005
STAGED_REACH = 0.70
RAMP_START_SHARE = 0.20
RAMP_END = 0.40
BIAS_MIN, BIAS_MAX = 2, 10
RULE5_SHARE = 1.0 / 3.0              # rule 5 weight / the county terms'
ITER_MIN, ITER_MAX = 5_000, 1_000_000


# ── Strength <-> weight ──────────────────────────────────────────────────────

def tp_weight(strength: float) -> int:
    """Total Perimeter weight for a strength (whole, as its slider is)."""
    if strength <= 0:
        return 0
    return max(1, int(round(G.budget_for(strength) / TP_REFERENCE)))


def tp_strength(weight: float) -> float:
    return G.strength_for(float(weight) * TP_REFERENCE)


def popdev_weight(strength: float, reference: float) -> float:
    """Population Deviation weight for a strength, at one decimal."""
    if strength <= 0:
        return 0.0
    return max(0.1, round(G.budget_for(strength) / max(reference, 1e-9), 1))


def popdev_strength(weight: float, reference: float) -> float:
    return G.strength_for(float(weight) * reference)


def dominance(strength: float) -> float:
    """How many 95th-percentile perimeter moves one violation costs, for a
    strength: the Goals ladder's shape, with Dominant at 5x."""
    if strength <= 0:
        return 0.0
    return DOMINANCE_AT_DOMINANT * G.budget_for(strength) / G.budget_for(100)


def dominance_strength(multiple: float) -> float:
    if multiple <= 0:
        return 0.0
    return G.strength_for(multiple / DOMINANCE_AT_DOMINANT * G.budget_for(100))


def perimeter_scale(test: GeographyTest | None) -> float:
    """The probe's 95th-percentile |change| in the Total Perimeter penalty,
    or 1 point when there is no probe (or every sampled move left it)."""
    p95 = test.probe.perimeter_p95 if test is not None and test.probe else 0.0
    return p95 if p95 > 0 else 1.0


def wasserman_weight(multiple: float, w_tp: float, p95: float) -> int:
    """The weight per Wasserman term at which one violation unit (10 points)
    costs ``multiple`` times ``w_tp * p95``. Rounded up, so the multiple is
    at least what was asked for; whole, as its sliders are."""
    if multiple <= 0:
        return 0
    return max(1, int(math.ceil(multiple * w_tp * p95 / WASSERMAN_SCALE - 1e-9)))


def multiple_of(weight: float, w_tp: float, p95: float) -> float:
    """What a Wasserman weight buys: one violation's cost over the p95
    perimeter move."""
    denom = float(w_tp) * float(p95)
    return float(weight) * WASSERMAN_SCALE / denom if denom > 0 else math.inf


def county_bias(cross_share: float) -> int:
    """B = clamp(2 / cross_share, 2, 10), whole (its slider is)."""
    if not cross_share > 0:
        return BIAS_MAX
    return int(round(min(BIAS_MAX, max(BIAS_MIN, 2.0 / cross_share))))


def subunit_weight(weight_wasserman: float, share: float = RULE5_SHARE) -> float:
    """Rule 5's weight: ``share`` of the county terms' weight, to two
    decimals (its slider is a float), and never 0 while theirs is not."""
    if weight_wasserman <= 0 or share <= 0:
        return 0.0
    return max(0.01, round(float(weight_wasserman) * float(share), 2))


def subunit_bias(cross_share: float, county: float) -> int:
    """Sub-unit-edge bias: clamp(2 / share, 2, 10) like the county one,
    kept at or below the County-Edge Bias."""
    return int(max(1, min(county_bias(cross_share), int(county))))


def iterations(n_units: int, num_districts: int) -> int:
    """100 * sqrt(units * districts), two significant figures, clamped."""
    raw = 100.0 * math.sqrt(max(1, n_units) * max(1, num_districts))
    raw = min(ITER_MAX, max(ITER_MIN, raw))
    digits = int(math.floor(math.log10(raw))) - 1
    return int(min(ITER_MAX, max(ITER_MIN, round(raw, -digits))))


def initial_temperature(test: GeographyTest | None, w_tp: float,
                        w_wass: float, start_share: float = 1.0,
                        w_sub: float = 0.0) -> float:
    """Median |change in the total| over the probe, at the starting weights.
    Falls back to the perimeter part alone, then to 1."""
    if test is None or test.probe is None or test.probe.n == 0:
        return 1.0
    w_v = float(w_wass) * WASSERMAN_SCALE * float(start_share)
    w_s = float(w_sub) * WASSERMAN_SCALE * float(start_share)
    med = float(np.median(test.probe.total_deltas(w_tp, w_v, w_s)))
    if med > 0:
        return round(med, 3)
    fallback = w_tp * test.probe.perimeter_median
    return round(fallback, 3) if fallback > 0 else 1.0


# ── Wasserman ────────────────────────────────────────────────────────────────

@dataclass
class WassermanGuide:
    tolerance: float = 0.001
    staged: bool = False
    staged_tolerance: float = STAGED_TOLERANCE
    staged_reach: float = STAGED_REACH
    weight_tp: int = 28
    dominance: float = DOMINANCE_AT_DOMINANT
    weight_wasserman: int = 1
    ramp: bool = True
    ramp_start_share: float = RAMP_START_SHARE
    ramp_end: float = RAMP_END
    weight_popdev: float = 0.0
    county_bias: int = 5
    # Rule 5, only with a sub-unit column loaded
    has_subunits: bool = False
    rule5_share: float = RULE5_SHARE
    weight_subunits: float = 0.0
    subunit_bias: int = 1
    rule5_allowed: int = 0
    iterations: int = 20_000
    initial_temp: float = 1.0
    compliant_start: bool = True
    recalibrate: bool = True
    p95: float = 1.0                 # the probe's, for the dialog's line

    @property
    def multiple(self) -> float:
        return multiple_of(self.weight_wasserman, self.weight_tp, self.p95)

    def refresh(self, test: GeographyTest | None) -> None:
        """Recompute the values that follow from others: the Wasserman
        weight from the dominance and the Total Perimeter weight, and the
        temperature from both."""
        self.p95 = perimeter_scale(test)
        self.weight_wasserman = wasserman_weight(self.dominance, self.weight_tp,
                                                 self.p95)
        self.weight_subunits = (subunit_weight(self.weight_wasserman,
                                               self.rule5_share)
                                if self.has_subunits else 0.0)
        self.initial_temp = initial_temperature(
            test, self.weight_tp, self.weight_wasserman,
            self.ramp_start_share if self.ramp else 1.0,
            self.weight_subunits)


def suggest_wasserman(test: GeographyTest, *, tolerance: float = 0.001,
                      popdev_reference: float | None = None) -> WassermanGuide:
    """The guided settings for Least perimeter (Wasserman)."""
    ref = (G.active_reference().get("pop_deviation", 60.0)
           if popdev_reference is None else popdev_reference)
    staged = bool(test.granularity_warning)
    guide = WassermanGuide(
        tolerance=tolerance, staged=staged,
        weight_tp=tp_weight(TP_STRENGTH),
        weight_popdev=(popdev_weight(POPDEV_STRENGTH_STAGED, ref)
                       if staged else 0.0),
        county_bias=county_bias(test.cross_share),
        has_subunits=bool(test.n_subunits),
        iterations=iterations(test.n_units, test.num_districts))
    if guide.has_subunits:
        guide.subunit_bias = subunit_bias(test.subunit_cross_share,
                                          guide.county_bias)
    guide.refresh(test)
    return guide
