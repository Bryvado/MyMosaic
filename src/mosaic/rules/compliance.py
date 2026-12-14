"""Live compliance: does a plan meet every rule of the active rule set?

``ComplianceEvaluator.evaluate`` checks one plan from scratch -- O(units +
counties x districts), fast enough for every accepted plan -- and returns a
ComplianceReport: one RuleCheck per rule, plus the plan's total perimeter.

Least perimeter (Wasserman):

1. Whole units: a plan assigns units, so it can never split one. Always met.
2. Population: every district within the rule's tolerance of ideal.
3. Whole districts: each county holds at least floor(P_c / I) districts that
   lie entirely inside it (every unit of the district in the county). Counties
   short are named; a short link county is marked, since rule 3 may be waived
   there, but it still fails the check -- waiving is a judgement, not a count.
4. Splits: sum over counties of (districts touching it - 1), counting a
   district as touching a county when it holds people from it, at most k - 1.
5. Sub-units, when a sub-unit column is loaded in Shapefile Setup: rule 5
   applies within each county, so a piece is the units of one sub-unit inside
   one county. A piece of P people touches no more than
   min_d = max(1, ceil(P / (I (1 + t)))) districts; the excess is the sum of
   max(0, touches - min_d). "No more than necessary" is a judgement, so the
   check passes at or under the excess the rule set allows (0 by default).
   The five pieces with the most excess are named.

Texas House county rule: whole units, every district within the legal
variation, and no county rule violations (V = 0).

``BestCompliantTracker`` keeps the plan with the lowest total perimeter
(Wasserman) or the lowest score (House) among plans that pass every check;
it never stores a plan with a failing check.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mosaic import county_rule as CR
from mosaic.rules import HOUSE, WASSERMAN
from mosaic.rules.geography import county_graph, link_counties
from mosaic.scoring.subunit_splits import build_subunit_data, subunit_counts
from mosaic.scoring.total_perimeter import cut_length, total_perimeter

# Rule 2 is met within this many people of the limit: the run's own checks
# compare floats, and a plan the run accepted must not read as failing.
_EPS = 1e-9


@dataclass(frozen=True)
class RuleCheck:
    key: str           # "units" | "population" | "whole" | "splits" | "subunits" | "county_rule"
    label: str         # "Rule 2: population"
    passed: bool
    value: str         # what was measured, against what
    detail: str = ""   # county names and the like


@dataclass(frozen=True)
class ComplianceReport:
    rule_set: str
    checks: tuple
    max_deviation: float          # fraction of ideal
    total_splits: int = 0
    split_cap: int = 0
    shortfall: int = 0
    short_counties: tuple = ()
    subunit_splits: int | None = None      # pieces split beyond min_d
    subunit_excess: int | None = None      # sum of max(0, touches - min_d)
    subunit_worst: tuple = ()              # ((name, excess, touches, min_d), ...)
    violations: int | None = None  # House V
    perimeter: float | None = None  # native units
    perimeter_km: float | None = None
    iteration: int = 0

    @property
    def all_pass(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failing(self) -> list[str]:
        return [c.key for c in self.checks if not c.passed]


class ComplianceEvaluator:
    """Checks plans against one rule set on one map."""

    def __init__(self, rule_set: str, populations, num_districts: int,
                 tolerance: float, *, county_ids=None, county_names=None,
                 perimeter_data=None, edge_u=None, edge_v=None,
                 subunit_ids=None, subunit_names=None,
                 rule5_allowed: int = 0):
        self.rule_set = rule_set
        self.k = int(num_districts)
        self.pops = np.asarray(populations, dtype=np.float64)
        self.ideal = float(self.pops.sum()) / self.k
        self.tolerance = float(tolerance)
        self.perimeter_data = perimeter_data
        self.county_ids = (None if county_ids is None
                           else np.asarray(county_ids, dtype=np.int64))
        self.county_names = list(county_names or [])
        self.links: set[int] = set()
        if self.county_ids is not None:
            self.n_counties = int(self.county_ids.max()) + 1
            self.county_pops = np.bincount(self.county_ids, weights=self.pops,
                                           minlength=self.n_counties)
            self.required = np.floor(self.county_pops / max(self.ideal, 1.0)
                                     ).astype(np.int64)
            if edge_u is not None and edge_v is not None:
                self.links = link_counties(county_graph(
                    edge_u, edge_v, self.county_ids, self.n_counties))
        else:
            self.n_counties = 0
        # Sub-unit ids are -1 for a unit in no sub-unit.
        self.subunit_names = list(subunit_names or [])
        self.rule5_allowed = max(0, int(rule5_allowed))
        self.subunits = None
        if subunit_ids is not None and rule_set == WASSERMAN:
            self.subunits = build_subunit_data(
                subunit_ids, self.pops, self.ideal, self.tolerance,
                county_ids=self.county_ids, subunit_names=self.subunit_names)

    # -- pieces ---------------------------------------------------------------

    def _name(self, c: int) -> str:
        return str(self.county_names[c]) if c < len(self.county_names) else str(c)

    def district_pops(self, assignment) -> np.ndarray:
        return np.bincount(np.asarray(assignment), weights=self.pops,
                           minlength=self.k)

    def county_counts(self, assignment):
        """(total splits, per-county whole districts) for a plan."""
        a = np.asarray(assignment, dtype=np.int64)
        cid = self.county_ids
        cxd = np.bincount(cid * self.k + a, weights=self.pops,
                          minlength=self.n_counties * self.k
                          ).reshape(self.n_counties, self.k)
        touches = (cxd > 0).sum(axis=1)
        total = int(np.maximum(touches - 1, 0).sum())
        # Whole: every unit of the district (populated or not) in one county.
        lo = np.full(self.k, np.iinfo(np.int64).max, dtype=np.int64)
        hi = np.full(self.k, -1, dtype=np.int64)
        np.minimum.at(lo, a, cid)
        np.maximum.at(hi, a, cid)
        whole_d = (hi >= 0) & (lo == hi)
        whole = np.bincount(hi[whole_d], minlength=self.n_counties)
        return total, whole

    # -- the check ------------------------------------------------------------

    def evaluate(self, assignment, iteration: int = 0) -> ComplianceReport:
        a = np.asarray(assignment)
        dp = self.district_pops(a)
        dev = float(np.max(np.abs(dp - self.ideal))) / self.ideal if self.k else 0.0
        ok_pop = dev <= self.tolerance + _EPS
        checks = [RuleCheck("units", "Rule 1: whole units", True,
                            "every unit in one district")]
        checks.append(RuleCheck(
            "population", "Rule 2: population", ok_pop,
            f"max deviation {dev * 100:.3f}% (limit {self.tolerance * 100:g}%)"))
        perimeter = km = None
        if self.perimeter_data is not None:
            perimeter = total_perimeter(cut_length(a, self.perimeter_data),
                                        self.perimeter_data)
            km = self.perimeter_data.to_km(perimeter)
        if self.rule_set == HOUSE:
            return self._house(a, checks, dev, perimeter, km, iteration)

        total = cap = shortfall = 0
        short_names: tuple = ()
        sub_splits = None
        if self.county_ids is not None:
            total, whole = self.county_counts(a)
            cap = max(0, self.k - 1)
            short = np.maximum(self.required - whole, 0)
            shortfall = int(short.sum())
            short_names = tuple(
                f"{self._name(c)} ({int(short[c])}"
                + (", link county" if c in self.links else "") + ")"
                for c in np.flatnonzero(short))
            checks.append(RuleCheck(
                "whole", "Rule 3: whole districts", shortfall == 0,
                f"shortfall {shortfall} of {int(self.required.sum())} required",
                ", ".join(short_names)))
            checks.append(RuleCheck(
                "splits", "Rule 4: county splits", total <= cap,
                f"{total} splits (cap {cap})"))
        sub_excess = None
        worst: tuple = ()
        if self.subunits is not None:
            data = self.subunits
            sc = subunit_counts(a, data, self.k, self.pops)
            sub_splits, sub_excess = sc.split_pieces, sc.excess
            # The five pieces with the most excess; ties by size, then name.
            order = sorted(np.flatnonzero(sc.excess_by_piece),
                           key=lambda p: (-int(sc.excess_by_piece[p]),
                                          -float(data.piece_pop[p]),
                                          data.piece_name(p, self.county_names)))
            worst = tuple(
                (data.piece_name(p, self.county_names),
                 int(sc.excess_by_piece[p]), int(sc.touches[p]),
                 int(data.min_d[p]))
                for p in order[:5])
            allowed = self.rule5_allowed
            checks.append(RuleCheck(
                "subunits", "Rule 5: sub-units", sub_excess <= allowed,
                f"{sub_splits} split piece(s), excess {sub_excess} "
                f"(allowed {allowed})",
                ", ".join(f"{n} +{e} ({t} districts, needs {m})"
                          for n, e, t, m in worst)))
        return ComplianceReport(
            rule_set=WASSERMAN, checks=tuple(checks), max_deviation=dev,
            total_splits=int(total), split_cap=int(cap),
            shortfall=int(shortfall), short_counties=short_names,
            subunit_splits=sub_splits, subunit_excess=sub_excess,
            subunit_worst=worst, perimeter=perimeter, perimeter_km=km,
            iteration=int(iteration))

    def _house(self, a, checks, dev, perimeter, km, iteration):
        v = None
        if self.county_ids is not None:
            tally = CR.RuleTally(self.county_ids, self.pops, self.k,
                                 self.ideal, self.tolerance, a)
            v = int(tally.V)
            bad = np.flatnonzero(tally.viol > 0)
            checks.append(RuleCheck(
                "county_rule", "County rule", v == 0, f"V = {v}",
                ", ".join(self._name(int(c)) for c in bad[:12])))
        return ComplianceReport(
            rule_set=HOUSE, checks=tuple(checks), max_deviation=dev,
            violations=v, perimeter=perimeter, perimeter_km=km,
            iteration=int(iteration))


class BestCompliantTracker:
    """The best plan that passes every check, apart from the best score.

    ``criterion`` "perimeter" ranks by total perimeter (lower is better),
    falling back to the score when the map has no perimeter data; "score"
    ranks by the score handed in. A report with any failing check is never
    stored, whatever its value.
    """

    def __init__(self, criterion: str = "perimeter"):
        self.criterion = criterion
        self.assignment: np.ndarray | None = None
        self.report: ComplianceReport | None = None
        self.value: float | None = None
        self.iteration = -1

    def offer(self, assignment, report: ComplianceReport,
              score: float | None = None) -> bool:
        """Keep ``assignment`` if it passes and beats the best so far."""
        if report is None or not report.all_pass:
            return False
        value = (report.perimeter
                 if self.criterion == "perimeter" and report.perimeter is not None
                 else score)
        if value is None or not np.isfinite(value):
            return False
        if self.value is not None and not value < self.value - 1e-12:
            return False
        self.assignment = np.asarray(assignment).copy()
        self.report = report
        self.value = float(value)
        self.iteration = int(report.iteration)
        return True

    def rescore(self, score: float | None) -> None:
        """The weights changed: the stored plan's score, in the new units.

        Only the score criterion is in score units; a perimeter is a
        length and does not move with the weights.
        """
        if (self.criterion == "score" and self.assignment is not None
                and score is not None and np.isfinite(score)):
            self.value = float(score)
