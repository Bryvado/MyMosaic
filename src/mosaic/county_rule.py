"""The Texas House county rule: a county-line constraint phased in over a run.

Legal basis
-----------
Tex. Const. art. III, s. 26, as construed in Smith v. Craddick, 471 S.W.2d
375 (Tex. 1971) and Clements v. Valles, 620 S.W.2d 112 (Tex. 1981):

* A county whose population is slightly under or over the ideal, within
  permissible variation, must be its own district (Smith, point 2).
* A county must receive the districts its own population entitles it to when
  it substantially equals or exceeds the ideal (Smith, point 5); Nueces, at
  2.82 districts, was owed two districts wholly inside it (Clements).
* A county's surplus may be joined to a contiguous area of another county
  (Smith, point 4), but to one adjoining district, not two (Clements: Nueces,
  Denton, Brazoria).
* Counties too small for a district are joined whole to contiguous counties;
  district lines follow county lines; a county may be divided only if needed
  for equal population (Smith, point 1). Cuts fail if an alternative plan
  avoids them within roughly 10% total deviation (Clements).

Classification
--------------
With I the ideal district population, v the legal variation (the
per-district +/- deviation the law permits, a fraction; 5% by default) and
r = P_c / I, each county is one of:

    Exact fit  F = {N >= 1 : N(1-v) <= r <= N(1+v)} is non-empty. It must
               be exactly N whole districts for some N in F, with nothing
               crossing its line.
    Small      otherwise, r < 1. It must stay whole inside one district.
    Surplus    otherwise (r > 1). It is entitled to floor(r) districts wholly
               inside it, and its surplus may go to one crossing district.

The class depends only on the populations, I and v, so it is fixed for a run.
v is a setting of the rule, not the run's population tolerance t: t governs
which moves the chain may make (and the Tolerance Ratchet may tighten it),
while v decides what the law asks of each county.

Reaching zero
-------------
An exact fit split into N whole districts gives each of them r/N of the
ideal. So the rule can be met for that county only if some N in F also has
N(1-t) <= r <= N(1+t), i.e. r/N within t of 1. When t is tighter than that
for any N in F, the county is listed by ``unreachable`` and V cannot reach
zero: e.g. Harris at r = 24.349 with v = 5% has F = {24, 25}, but at t = 1%
neither 24.349/24 = 1.0145 nor 24.349/25 = 0.974 is allowed.

Violations
----------
From the county x district tally: touching_c (districts holding any of c's
population), inside_c (those of them wholly inside c) and crossing_c =
touching_c - inside_c.

    Exact fit:  min over N in F of [max(0, N - inside) + crossing]
    Small:      touching - 1
    Surplus:    max(0, floor(r) - inside) + max(0, crossing - 1)

For an exact fit, crossing does not depend on N and max(0, N - inside) never
falls as N grows, so the minimum is always at the smallest N in F; that N is
the one the tally, the County Rule view and the offending pieces use.

V is the sum over counties. "Holding population" means at least one precinct
with population above zero, which is how Classic Splitting counts a touch;
empty precincts never create a violation.

The offending pieces (a piece is one district's precincts inside one county)
are the ones whose precincts would have to move:

    Small:      every piece but the largest by population.
    Exact fit:  every piece of a crossing district.
    Surplus:    every crossing piece but the largest crossing piece.

Tally
-----
``RuleTally`` keeps V up to date move by move. It is integer throughout (it
counts populated precincts per county x district cell), which makes undoing a
move exact, and a move recounts only the counties its districts touch; no
precinct outside the move is looked at.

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

SMALL, EXACT, SURPLUS = 0, 1, 2
CLASS_LABELS = {SMALL: "Small", EXACT: "Exact fit", SURPLUS: "Surplus"}

DEFAULT_RAMP_START = 0.30
DEFAULT_LOCK = 0.70
DEFAULT_WEIGHT_END = 50.0
# Per-district +/- deviation used to classify counties (Exact fit / Small /
# Surplus) and to define F. Not the run's population tolerance.
DEFAULT_LEGAL_VARIATION = 0.05
RAMP_SLACK = 3.0
STALL_REJECTS = 100
STALL_RELIEF_ITERATIONS = 1000
# Total deviation (largest over + largest under) Clements measured cuts
# against; shown beside the plan's own, never enforced.
DEVIATION_REFERENCE = 0.10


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
    # v: classifies the counties and defines F. The run's tolerance still
    # governs moves.
    legal_variation: float = DEFAULT_LEGAL_VARIATION
    # p_repair at Lock (mosaic.recom.repair): the share of iterations that
    # propose a repair move rather than an ordinary one while V > 0. Ramp
    # rises to it from 0.02; Free proposes none.
    repair_rate: float = 0.25


# ── Classification ───────────────────────────────────────────────────────────

def fits(r: float, variation: float) -> list[int]:
    """Every N >= 1 with N(1-v) <= r <= N(1+v), smallest first. With the
    legal variation this is F; with the run's tolerance, the N the run's
    moves can reach."""
    t = min(max(float(variation), 0.0), 0.99)
    if not r > 0.0:
        return []
    lo = max(1, int(math.floor(r / (1.0 + t))))
    hi = int(math.ceil(r / (1.0 - t))) + 1
    return [n for n in range(lo, hi + 1) if n * (1.0 - t) <= r <= n * (1.0 + t)]


def exact_fit(r: float, legal: float):
    """The N in F that minimises max(0, N - inside) + crossing whatever the
    plan: the smallest. None when F is empty."""
    f = fits(r, legal)
    return f[0] if f else None


def classify(county_pops, ideal_pop: float, legal: float):
    """(kind, need, ratio) per county. kind is SMALL, EXACT or SURPLUS; need
    is N for an exact fit, floor(r) for a surplus county and 1 for a small
    one; ratio is r = P_c / I."""
    pops = np.asarray(county_pops, dtype=np.float64)
    ratio = pops / max(float(ideal_pop), 1e-12)
    kind = np.empty(len(pops), dtype=np.int8)
    need = np.empty(len(pops), dtype=np.int32)
    for c, r in enumerate(ratio):
        n = exact_fit(float(r), legal)
        if n is not None:
            kind[c], need[c] = EXACT, n
        elif r < 1.0:
            kind[c], need[c] = SMALL, 1
        else:
            kind[c], need[c] = SURPLUS, int(math.floor(r))
    return kind, need, ratio


def unreachable(county_pops, ideal_pop: float, legal: float,
                tolerance: float) -> list[tuple[int, float, list[int]]]:
    """Exact fit counties no N in F can be divided into at the run's
    tolerance t (no N in F has r/N within t of 1), as (county, r, F). While
    any is listed the rule cannot reach V = 0."""
    pops = np.asarray(county_pops, dtype=np.float64)
    ideal = max(float(ideal_pop), 1e-12)
    out = []
    for c, p in enumerate(pops):
        r = float(p) / ideal
        f = fits(r, legal)
        if f and not set(f) & set(fits(r, tolerance)):
            out.append((c, r, f))
    return out


def unreachable_text(items, names=None) -> str:
    """One line naming the counties ``unreachable`` returned, or ""."""
    if not items:
        return ""
    names = names or []
    parts = [f"{names[c] if c < len(names) else c} "
             f"(r {r:.3f}, N in {{{', '.join(str(n) for n in f)}}})"
             for c, r, f in items]
    shown = ", ".join(parts[:12]) + (
        f", and {len(parts) - 12} more" if len(parts) > 12 else "")
    k = len(items)
    return (f"The run tolerance is too tight to divide {k} exact fit "
            f"{'county' if k == 1 else 'counties'} into whole districts, so "
            f"the county rule cannot reach zero: {shown}.")


# ── Counting ─────────────────────────────────────────────────────────────────

@njit(cache=True)
def _county_violations(c, cells, touches, district_counties, kind, need):
    t = touches[c]
    if kind[c] == 0:                    # SMALL
        return max(0, t - 1)
    inside = 0
    for d in range(cells.shape[1]):
        if cells[c, d] > 0 and district_counties[d] == 1:
            inside += 1
    crossing = t - inside
    short = max(0, need[c] - inside)
    if kind[c] == 1:                    # EXACT
        return short + crossing
    return short + max(0, crossing - 1)


@njit(cache=True)
def _recount(cells, touches, district_counties, viol, kind, need):
    total = 0
    for c in range(cells.shape[0]):
        viol[c] = _county_violations(c, cells, touches, district_counties,
                                     kind, need)
        total += viol[c]
    return total


@njit(cache=True)
def _build(assignment, county_ids, populated, cells, touches,
           district_counties, viol, kind, need):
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
    return _recount(cells, touches, district_counties, viol, kind, need)


@njit(cache=True)
def _move(old, new, county_ids, populated, cells, touches, district_counties,
          viol, kind, need, dirty_c, dirty_d, total):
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
                                   kind, need)
            total += v - viol[c]
            viol[c] = v
    return total


class RuleTally:
    """V for one plan, updated in place as the plan moves."""

    def __init__(self, county_ids, populations, n_districts: int,
                 ideal_pop: float, legal: float, assignment):
        self.county_ids = np.ascontiguousarray(county_ids, dtype=np.int32)
        pops = np.asarray(populations, dtype=np.float64)
        self.populated = np.ascontiguousarray(pops > 0)
        n_counties = int(self.county_ids.max()) + 1 if len(pops) else 0
        self.county_pops = np.bincount(self.county_ids, weights=pops,
                                       minlength=n_counties)
        self.ideal_pop = float(ideal_pop)
        self.legal = float(legal)
        self.kind, self.need, self.ratio = classify(
            self.county_pops, self.ideal_pop, self.legal)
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
            self.viol, self.kind, self.need))
        return self.V

    def reclassify(self, legal: float) -> int:
        """Classify again for a new legal variation and recount every county
        from the tally (no precinct is read). Returns V."""
        legal = float(legal)
        if legal == self.legal:
            return self.V
        self.legal = legal
        kind, need, _ = classify(self.county_pops, self.ideal_pop, legal)
        if np.array_equal(kind, self.kind) and np.array_equal(need, self.need):
            return self.V
        self.kind, self.need = kind, need
        self.V = int(_recount(self.cells, self.touches,
                              self.district_counties, self.viol, self.kind,
                              self.need))
        return self.V

    def move(self, old, new) -> int:
        """Advance the tally from plan ``old`` to plan ``new``; returns V.
        Undo with ``move(new, old)``."""
        self.V = int(_move(
            old, new, self.county_ids, self.populated, self.cells,
            self.touches, self.district_counties, self.viol, self.kind,
            self.need, self._dirty_c, self._dirty_d, self.V))
        return self.V

    def inside(self) -> np.ndarray:
        """Districts wholly inside each county."""
        whole = self.district_counties == 1
        return ((self.cells > 0) & whole[None, :]).sum(axis=1)

    def contested(self) -> np.ndarray:
        """Counties the rule has something to say about: every exact fit and
        surplus county, and a small county touched by more than one
        district."""
        return (self.kind != SMALL) | (self.touches > 1)


def offending_pieces(cells, piece_pop, district_counties, kind) -> np.ndarray:
    """(C, D) bool: the pieces each county's violations ask to move."""
    out = np.zeros(cells.shape, dtype=bool)
    for c in range(cells.shape[0]):
        ds = np.flatnonzero(cells[c] > 0)
        if len(ds) <= 1 and kind[c] == SMALL:
            continue
        # Largest first; ties to the lower district number, so it is stable.
        order = ds[np.lexsort((ds, -piece_pop[c, ds]))]
        if kind[c] == SMALL:
            out[c, order[1:]] = True
            continue
        crossing = [d for d in order if district_counties[d] > 1]
        if kind[c] == EXACT:
            out[c, crossing] = True
        else:
            out[c, crossing[1:]] = True
    return out


def piece_populations(assignment, county_ids, populations, n_counties: int,
                      n_districts: int) -> np.ndarray:
    """(C, D) population of each county x district piece."""
    flat = (np.asarray(county_ids, dtype=np.int64) * n_districts
            + np.asarray(assignment, dtype=np.int64))
    return np.bincount(flat, weights=np.asarray(populations, dtype=np.float64),
                       minlength=n_counties * n_districts
                       ).reshape(n_counties, n_districts)


def rows_from(tally: RuleTally, piece_pop, pieces=None) -> list[dict]:
    """One dict per county with violations > 0, most first, then most people:
    county (index), population, ratio, kind, class, need, inside, touching,
    crossing, violations and pieces [(district, population)], largest
    first."""
    if pieces is None:
        pieces = offending_pieces(tally.cells, piece_pop,
                                  tally.district_counties, tally.kind)
    inside = tally.inside()
    rows = []
    for c in np.flatnonzero(tally.viol > 0):
        frags = sorted(((int(d), float(piece_pop[c, d]))
                        for d in np.flatnonzero(pieces[c])),
                       key=lambda f: (-f[1], f[0]))
        touching = int(tally.touches[c])
        rows.append({
            "county": int(c), "population": float(tally.county_pops[c]),
            "ratio": float(tally.ratio[c]), "kind": int(tally.kind[c]),
            "class": CLASS_LABELS[int(tally.kind[c])],
            "need": int(tally.need[c]),
            "inside": int(inside[c]), "touching": touching,
            "crossing": touching - int(inside[c]),
            "violations": int(tally.viol[c]), "pieces": frags,
        })
    rows.sort(key=lambda r: (-r["violations"], -r["population"], r["county"]))
    return rows


def county_table(assignment, county_ids, populations, n_districts: int,
                 ideal_pop: float, legal: float) -> list[dict]:
    """``rows_from`` for one plan, from scratch."""
    tally = RuleTally(county_ids, populations, n_districts, ideal_pop,
                      legal, assignment)
    pp = piece_populations(assignment, county_ids, populations,
                           len(tally.county_pops), n_districts)
    return rows_from(tally, pp)


def count_violations(assignment, county_ids, populations, n_districts: int,
                     ideal_pop: float, legal: float) -> int:
    return RuleTally(county_ids, populations, n_districts, ideal_pop,
                     legal, assignment).V


def violation_histogram(viol, contested) -> list[int]:
    """Contested counties with 0, 1, 2 and 3 or more violations."""
    v = np.asarray(viol)[np.asarray(contested, dtype=bool)]
    return [int((v == 0).sum()), int((v == 1).sum()), int((v == 2).sum()),
            int((v >= 3).sum())]


def brute_force_violations(assignment, county_ids, populations,
                           ideal_pop: float, legal: float,
                           classes: dict | None = None) -> int:
    """V straight from the definition, with sets. The reference the tally is
    tested against; far too slow for a run. ``classes`` ({county: (kind,
    need)}) fixes the classification instead of working it out from these
    populations."""
    t = float(legal)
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
        if classes is not None:
            kind, need = classes[c]
            ns = [need]
        else:
            r = pop / ideal_pop
            ns = [n for n in range(1, int(r * 2) + 3)
                  if n * (1 - t) <= r <= n * (1 + t)]
            if ns:
                kind, need = EXACT, None
            elif r < 1:
                kind, need = SMALL, 1
            else:
                kind, need = SURPLUS, math.floor(r)
        touches = touching.get(c, set())
        if kind == SMALL:
            total += max(0, len(touches) - 1)
            continue
        inside = sum(1 for d in touches if counties_of[d] == {c})
        crossing = len(touches) - inside
        if kind == EXACT:
            total += min(max(0, n - inside) + crossing for n in ns)
        else:
            total += max(0, need - inside) + max(0, crossing - 1)
    return total


# ── Phases ───────────────────────────────────────────────────────────────────

def ramp_weight(start: float, factor: float, frac: float) -> float:
    """The Ramp's weight curve: ``start`` grown geometrically to
    ``start * factor`` as ``frac`` goes from 0 to 1.

    Geometric rather than linear so each stretch of the ramp multiplies the
    weight by the same amount, which is what applying a rule delicately
    means: the search feels the same squeeze at the start of the ramp as at
    its end. The Wasserman rule set's ramp uses the same curve.
    """
    frac = min(1.0, max(0.0, frac))
    return start * factor ** frac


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
        self.weight = ramp_weight(self.weight_start, self.weight_factor, frac)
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
