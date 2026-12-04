"""The Texas House county rule: a county-line constraint phased in over a run.

Violations
----------
With I the ideal district population, for each county c of population P_c:

    touches_c  = districts holding any of c's population
    inside_c   = districts whose whole population is in c
    crossing_c = touches_c - inside_c

    small county (P_c <= I):  violations = touches_c - 1
    large county (P_c >  I):  violations = max(0, touches_c - ceil(P_c / I))
                                          + max(0, crossing_c - 1)

V is the sum over counties. "Holding population" means at least one precinct
with population above zero, which is how Classic Splitting counts a touch;
empty precincts never create a violation.

Tally
-----
``RuleTally`` keeps V up to date move by move. Classic Splitting rebuilds its
county x district matrix for every proposal, so there was no running tally to
share; this one is integer throughout (it counts populated precincts per
county x district cell), which makes undoing a move exact.

Phases
------
``RuleSchedule`` decides, per iteration, how much a violation costs and which
proposals are refused outright:

    Free   weight_start per violation; nothing is refused.
    Ramp   the weight grows geometrically to weight_end, and a ratchet refuses
           proposals whose V exceeds (lowest V since Ramp start) + slack, the
           slack shrinking linearly from 3 to 0.
    Lock   proposals that raise V are refused.

A proposal that does not raise V is never refused, in any phase: the cap can
fall below the current plan's V (the slack shrinks under it), and refusing
everything at or above the plan's own count would strand the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

FREE, RAMP, LOCK = "free", "ramp", "lock"
PHASE_LABELS = {FREE: "Free", RAMP: "Ramp", LOCK: "Lock"}

DEFAULT_RAMP_START = 0.30
DEFAULT_LOCK = 0.70
DEFAULT_WEIGHT_END = 50.0
RAMP_SLACK = 3.0
STALL_REJECTS = 100
STALL_RELIEF_ITERATIONS = 1000


@dataclass(frozen=True)
class CountyRuleConfig:
    enabled: bool = False
    ramp_start: float = DEFAULT_RAMP_START   # fraction of the run
    lock: float = DEFAULT_LOCK               # fraction of the run
    # Score added per violation in Free. 0 = automatic: the temperature of the
    # moment, so one extra violation is accepted about as often as any other
    # one-temperature uphill step (1 in e).
    weight_start: float = 0.0
    # The weight at Lock, as a multiple of the weight at Ramp start.
    weight_end: float = DEFAULT_WEIGHT_END


# ── Counting ─────────────────────────────────────────────────────────────────

def county_limits(county_pops: np.ndarray, ideal_pop: float):
    """(large, allowed) per county: whether P_c > I, and how many districts
    the county may touch (1 for a small county, ceil(P_c / I) otherwise)."""
    pops = np.asarray(county_pops, dtype=np.float64)
    large = pops > ideal_pop
    allowed = np.where(large, np.ceil(pops / ideal_pop), 1.0).astype(np.int32)
    return large, allowed


@njit(cache=True)
def _county_violations(c, cells, touches, district_counties, large, allowed):
    if not large[c]:
        return max(0, touches[c] - 1)
    crossing = 0
    for d in range(cells.shape[1]):
        if cells[c, d] > 0 and district_counties[d] > 1:
            crossing += 1
    return max(0, touches[c] - allowed[c]) + max(0, crossing - 1)


@njit(cache=True)
def _build(assignment, county_ids, populated, cells, touches,
           district_counties, viol, large, allowed):
    cells[:, :] = 0
    touches[:] = 0
    district_counties[:] = 0
    for i in range(len(assignment)):
        if populated[i]:
            c = county_ids[i]
            d = assignment[i]
            if cells[c, d] == 0:
                touches[c] += 1
                district_counties[d] += 1
            cells[c, d] += 1
    total = 0
    for c in range(cells.shape[0]):
        viol[c] = _county_violations(c, cells, touches, district_counties,
                                     large, allowed)
        total += viol[c]
    return total


@njit(cache=True)
def _move(old, new, county_ids, populated, cells, touches, district_counties,
          viol, large, allowed, dirty_c, dirty_d, total):
    """Apply old -> new to the tally and return the new V.

    A county's count can change only if one of its cells did, or if a
    district touching it changed how many counties it touches; both kinds of
    county are touched by a district that gained or lost precincts, so those
    districts' columns name every county to recount.
    """
    n_d = 0
    n_c = 0
    for i in range(len(old)):
        a = old[i]
        b = new[i]
        if a == b:
            continue
        if not dirty_d[a]:
            dirty_d[a] = True
            n_d += 1
        if not dirty_d[b]:
            dirty_d[b] = True
            n_d += 1
        if not populated[i]:
            continue
        c = county_ids[i]
        cells[c, a] -= 1
        if cells[c, a] == 0:
            touches[c] -= 1
            district_counties[a] -= 1
            # No longer touched by `a`, so its column will not name it.
            if not dirty_c[c]:
                dirty_c[c] = True
                n_c += 1
        if cells[c, b] == 0:
            touches[c] += 1
            district_counties[b] += 1
        cells[c, b] += 1
    if n_d == 0:
        return total
    n_counties, n_districts = cells.shape
    for d in range(n_districts):
        if dirty_d[d]:
            dirty_d[d] = False
            for c in range(n_counties):
                if cells[c, d] > 0:
                    dirty_c[c] = True
    for c in range(n_counties):
        if dirty_c[c]:
            dirty_c[c] = False
            v = _county_violations(c, cells, touches, district_counties,
                                   large, allowed)
            total += v - viol[c]
            viol[c] = v
    return total


class RuleTally:
    """V for one plan, updated in place as the plan moves."""

    def __init__(self, county_ids, populations, n_districts: int,
                 ideal_pop: float, assignment):
        self.county_ids = np.ascontiguousarray(county_ids, dtype=np.int32)
        pops = np.asarray(populations, dtype=np.float64)
        self.populated = np.ascontiguousarray(pops > 0)
        n_counties = int(self.county_ids.max()) + 1 if len(pops) else 0
        self.county_pops = np.bincount(self.county_ids, weights=pops,
                                       minlength=n_counties)
        self.large, self.allowed = county_limits(self.county_pops, ideal_pop)
        self.cells = np.zeros((n_counties, n_districts), dtype=np.int32)
        self.touches = np.zeros(n_counties, dtype=np.int32)
        self.district_counties = np.zeros(n_districts, dtype=np.int32)
        self.viol = np.zeros(n_counties, dtype=np.int32)
        self._dirty_c = np.zeros(n_counties, dtype=np.bool_)
        self._dirty_d = np.zeros(n_districts, dtype=np.bool_)
        self.V = 0
        self.rebuild(assignment)

    def rebuild(self, assignment) -> int:
        self.V = int(_build(
            np.ascontiguousarray(assignment, dtype=np.int32), self.county_ids,
            self.populated, self.cells, self.touches, self.district_counties,
            self.viol, self.large, self.allowed))
        return self.V

    def move(self, old, new) -> int:
        """Advance the tally from plan ``old`` to plan ``new``; returns V.
        Undo with ``move(new, old)``."""
        self.V = int(_move(
            old, new, self.county_ids, self.populated, self.cells,
            self.touches, self.district_counties, self.viol, self.large,
            self.allowed, self._dirty_c, self._dirty_d, self.V))
        return self.V


def county_table(assignment, county_ids, populations, n_districts: int,
                 ideal_pop: float) -> list[dict]:
    """One dict per county, from scratch: county (index), population, large,
    allowed, touching, inside, crossing, violations."""
    tally = RuleTally(county_ids, populations, n_districts, ideal_pop,
                      assignment)
    touched = tally.cells > 0
    whole = tally.district_counties == 1
    inside = (touched & whole[None, :]).sum(axis=1)
    rows = []
    for c in range(len(tally.county_pops)):
        t = int(tally.touches[c])
        rows.append({
            "county": c, "population": float(tally.county_pops[c]),
            "large": bool(tally.large[c]), "allowed": int(tally.allowed[c]),
            "touching": t, "inside": int(inside[c]),
            "crossing": t - int(inside[c]),
            "violations": int(tally.viol[c]),
        })
    return rows


def count_violations(assignment, county_ids, populations, n_districts: int,
                     ideal_pop: float) -> int:
    return RuleTally(county_ids, populations, n_districts, ideal_pop,
                     assignment).V


def brute_force_violations(assignment, county_ids, populations,
                           ideal_pop: float) -> int:
    """V straight from the definition, with sets. The reference the tally is
    tested against; far too slow for a run."""
    county_pop: dict[int, float] = {}
    touching: dict[int, set] = {}
    counties_of: dict[int, set] = {}
    for d, c, p in zip(assignment, county_ids, populations, strict=True):
        c, d, p = int(c), int(d), float(p)
        county_pop[c] = county_pop.get(c, 0.0) + p
        if p > 0:
            touching.setdefault(c, set()).add(d)
            counties_of.setdefault(d, set()).add(c)
    total = 0
    for c, pop in county_pop.items():
        touches = touching.get(c, set())
        if pop <= ideal_pop:
            total += max(0, len(touches) - 1)
            continue
        inside = sum(1 for d in touches if counties_of[d] == {c})
        crossing = len(touches) - inside
        total += (max(0, len(touches) - math.ceil(pop / ideal_pop))
                  + max(0, crossing - 1))
    return total


# ── Phases ───────────────────────────────────────────────────────────────────

class RuleSchedule:
    """The rule's phase, weight and ratchet through one run.

    The run calls ``begin`` at the top of every iteration, ``allows`` on each
    valid proposal's V, then ``refused`` or ``passed``, and ``took`` when a
    plan is accepted.
    """

    def __init__(self, config: CountyRuleConfig, max_iterations: int,
                 start_locked: bool = False):
        ramp = min(1.0, max(0.0, float(config.ramp_start)))
        lock = min(1.0, max(ramp, float(config.lock)))
        self.ramp_iter = int(ramp * max_iterations)
        self.lock_iter = int(lock * max_iterations)
        self.start_locked = bool(start_locked)
        self.auto_weight = not config.weight_start > 0.0
        self.weight_start = float(config.weight_start) if not self.auto_weight else 0.0
        self.weight_factor = max(1.0, float(config.weight_end))
        self.phase = LOCK if start_locked else FREE
        self.weight = self.weight_start
        self.cap = None             # lowest V since Ramp start
        self.slack = 0              # whole violations above the cap allowed
        self.rejects = 0            # proposals the rule refused, this run
        self.stalls = 0
        self._streak = 0
        self._relief_until = 0
        self._weight_frozen = False

    # -- per iteration ---------------------------------------------------------

    def phase_at(self, iteration: int) -> str:
        if self.start_locked or iteration > self.lock_iter:
            return LOCK
        return RAMP if iteration > self.ramp_iter else FREE

    def begin(self, iteration: int, current_v: int, temperature) -> str | None:
        """Set the phase, weight and slack for this iteration. Returns the
        phase just left when this iteration starts a new one, else None."""
        phase = self.phase_at(iteration)
        left = None
        if phase != self.phase:
            left = self.phase
            self.phase = phase
            self._streak = 0
        if phase == FREE:
            if self.auto_weight:
                self.weight_start = _auto_weight(temperature)
            self.weight = self.weight_start
            return left
        if not self._weight_frozen:
            # The weight the ramp grows from is the one Free ended on.
            if self.auto_weight:
                self.weight_start = _auto_weight(temperature)
            self._weight_frozen = True
        if self.cap is None:
            self.cap = int(current_v)
        if phase == LOCK:
            self.weight = self.weight_start * self.weight_factor
            self.slack = 0
            self.cap = min(self.cap, int(current_v))
            return left
        span = max(1, self.lock_iter - self.ramp_iter)
        frac = min(1.0, max(0.0, (iteration - self.ramp_iter) / span))
        self.weight = self.weight_start * self.weight_factor ** frac
        # Whole violations: 3, then 2, then 1 for a third of the ramp each,
        # and 0 only as it ends.
        self.slack = int(math.ceil(RAMP_SLACK * (1.0 - frac) - 1e-9))
        if iteration <= self._relief_until:
            self.slack += 1
        return left

    @property
    def limit(self):
        """The highest V the ratchet lets a proposal have (before the
        never-refuse-a-non-raising-move allowance); None in Free."""
        if self.phase == FREE or self.cap is None:
            return None
        return self.cap + self.slack

    def allows(self, proposed_v: int, current_v: int) -> bool:
        if self.phase == FREE or proposed_v <= current_v:
            return True
        if self.phase == LOCK:
            return False
        return proposed_v <= self.cap + self.slack

    def refused(self, iteration: int) -> bool:
        """Count a refusal. True when this one completes a stall: a hundred
        refusals in a row."""
        self.rejects += 1
        self._streak += 1
        if self._streak < STALL_REJECTS:
            return False
        self._streak = 0
        self.stalls += 1
        if self.phase == RAMP:
            self._relief_until = iteration + STALL_RELIEF_ITERATIONS
        return True

    def passed(self) -> None:
        self._streak = 0

    def took(self, v: int) -> None:
        """An accepted plan has V = v."""
        if self.cap is not None and v < self.cap:
            self.cap = int(v)

    def rescale(self, factor: float) -> None:
        """Scores were rescaled by ``factor`` (a reweight); keep a violation
        costing the same relative to them."""
        if factor > 0.0 and math.isfinite(factor):
            self.weight_start *= factor
            self.weight *= factor

    @property
    def ranked(self) -> bool:
        """Is the best plan judged on V first? From Ramp start on."""
        return self.phase != FREE


def _auto_weight(temperature) -> float:
    if temperature is None or not temperature > 0.0 or not math.isfinite(temperature):
        return 1.0
    return float(temperature)
