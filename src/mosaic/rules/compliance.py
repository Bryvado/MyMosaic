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
5. Sub-units, when a sub-unit column is loaded: no sub-unit small enough to
   fit in one district is split between districts.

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
    subunit_splits: int | None = None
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
                 subunit_ids=None, subunit_names=None):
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
        self.subunit_ids = (None if subunit_ids is None
                            else np.asarray(subunit_ids, dtype=np.int64))
        self.subunit_names = list(subunit_names or [])
        if self.subunit_ids is not None:
            self.n_subunits = int(self.subunit_ids.max()) + 1
            sub_pops = np.bincount(self.subunit_ids, weights=self.pops,
                                   minlength=self.n_subunits)
            # A sub-unit larger than one district must be split; rule 5 asks
            # only that the ones that fit are not.
            self.subunit_fits = (sub_pops > 0) & (
                sub_pops <= self.ideal * (1.0 + self.tolerance) + _EPS)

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
        if self.subunit_ids is not None:
            sk = self.subunit_ids * self.k + np.asarray(a, dtype=np.int64)
            sxd = np.bincount(sk, weights=self.pops,
                              minlength=self.n_subunits * self.k
                              ).reshape(self.n_subunits, self.k)
            split = ((sxd > 0).sum(axis=1) > 1) & self.subunit_fits
            sub_splits = int(split.sum())
            names = [self.subunit_names[s] if s < len(self.subunit_names)
                     else str(s) for s in np.flatnonzero(split)[:12]]
            checks.append(RuleCheck(
                "subunits", "Rule 5: sub-units", sub_splits == 0,
                f"{sub_splits} split", ", ".join(map(str, names))))
        return ComplianceReport(
            rule_set=WASSERMAN, checks=tuple(checks), max_deviation=dev,
            total_splits=int(total), split_cap=int(cap),
            shortfall=int(shortfall), short_counties=short_names,
            subunit_splits=sub_splits, perimeter=perimeter, perimeter_km=km,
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
