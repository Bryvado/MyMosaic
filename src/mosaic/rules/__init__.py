"""Rule sets: map-wide rule systems the Rules menu packages up.

A rule set is a named package: a geography test of the loaded map, guided
settings computed from it, an Apply that puts them on the widgets, and live
compliance tracking while a run goes. Two ship:

* ``wasserman`` -- Least perimeter (Wasserman): whole units (rule 1), a hard
  population tolerance (rule 2), floor(P_c / I) whole districts in each county
  (rule 3), at most k - 1 county splits (rule 4), no sub-unit (city or
  town) piece of a county split among more districts than its size needs,
  when a sub-unit column is loaded in Shapefile Setup (rule 5), and among
  plans that meet all of them the one with the least total perimeter.
* ``house`` -- the Texas House county rule (mosaic.county_rule), moved here
  from Annealing Settings.

Nothing in this package imports Dear PyGui. The geography test, the probe,
the guided settings, the compliance check and the best-compliant tracker are
plain functions and classes over the runner's arrays, so they can be tested
without a window.
"""
from __future__ import annotations

from dataclasses import dataclass

WASSERMAN = "wasserman"
HOUSE = "house"
NONE = "none"


@dataclass(frozen=True)
class RuleSetInfo:
    key: str
    title: str          # "Least perimeter (Wasserman)"
    menu_label: str     # the Rules menu item, with its ellipsis
    preset_stem: str    # presets/<stem>_<shapefile>.toml
    tolerance: float    # the rule set's own population tolerance (fraction)


RULE_SETS: dict[str, RuleSetInfo] = {
    WASSERMAN: RuleSetInfo(WASSERMAN, "Least perimeter (Wasserman)",
                           "Least perimeter (Wasserman)...",
                           "rules_wasserman", 0.001),
    # The House rule's own variation is its legal variation (+/- 5% by
    # default); the run's tolerance still governs moves.
    HOUSE: RuleSetInfo(HOUSE, "Texas House county rule",
                       "Texas House county rule...", "rules_house", 0.05),
}


def title(key: str | None) -> str:
    """The rule set's name, or "none"."""
    info = RULE_SETS.get(key or "")
    return info.title if info is not None else "none"


@dataclass(frozen=True)
class RuleSetRun:
    """What one run needs from the active rule set.

    Put on SharedState as ``rule_set`` when a run starts; None when no rule
    set is active, and then nothing a run does changes.

    ``tolerance`` is rule 2's limit (Wasserman) or the legal variation
    (House). ``staged`` starts the run looser and has the Tolerance Ratchet
    reach ``tolerance`` by ``staged_reach`` of the run. ``ramp`` grows the
    Wasserman weights from ``ramp_start_share`` of full to full over the first
    ``ramp_end`` of the run, the way the House rule's Ramp grows its weight.
    """

    key: str
    tolerance: float
    staged: bool = False
    staged_reach: float = 0.70
    ramp: bool = False
    ramp_start_share: float = 0.2
    ramp_end: float = 0.40
    compliant_start: bool = False
    # Rule 5: the Sub-unit-edge bias for the run's moves (1 = off), and the
    # most sub-unit excess a plan may have and still count as compliant.
    subunit_bias: float = 1.0
    rule5_allowed: int = 0

    @property
    def title(self) -> str:
        return title(self.key)

    def ramp_iterations(self, max_iterations: int) -> int:
        """How many iterations the Wasserman ramp spans; 0 without one."""
        if not self.ramp or self.key != WASSERMAN:
            return 0
        return max(0, int(self.ramp_end * max_iterations))

    def ramp_share(self, iteration: int, max_iterations: int) -> float:
        """The share of the Wasserman weights the chain accepts on at
        ``iteration``: ``ramp_start_share`` at the start, growing on the
        House rule's Ramp curve to 1 at ``ramp_end`` of the run, and 1 from
        there on (and always, without a ramp)."""
        span = self.ramp_iterations(max_iterations)
        if span <= 0 or iteration >= span:
            return 1.0
        from mosaic.county_rule import ramp_weight
        s = min(1.0, max(1e-6, float(self.ramp_start_share)))
        return min(1.0, ramp_weight(s, 1.0 / s, iteration / span))
