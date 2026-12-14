"""The geography test: what the loaded map allows before any plan is drawn.

For k districts at a tolerance t it works out the ideal population I, the
people tolerance floor(I * t) and the allowed range; how coarse the units are
against the width of that band; and, per county, P_c / I, the whole districts
rule 3 requires (floor(P_c / I)), the population left over, and three flags:

* exact fit, not at t -- within the House rule's legal variation of a whole
  number of districts, yet no whole number of districts fits the county at
  t (the existing House-rule warning, ``county_rule.unreachable``). Its
  remainder has to cross the county line.
* link -- an articulation point of the county adjacency graph: removing it
  disconnects the other counties, so it may be "the only geographic link
  between counties", where rule 3 may be waived.
* leftover short -- a county with whole districts to hold whose leftover,
  even with the whole leftover of any one neighbour, is short of a district:
  the district holding it has to reach into a third county or cut into a
  neighbour's whole districts, which costs splits.

Statewide it adds the required whole districts, the rule 4 split cap k - 1,
and a population-only lower bound on splits: a district holds at most
I + floor(I * t) people, so a county of P_c people touches at least
ceil(P_c / (I + floor(I * t))) districts.

With a sub-unit column (Shapefile Setup), it adds rule 5's side: how many
sub-units and pieces there are (a piece is one sub-unit's units inside one
county), the pieces too big for one district with the min_d
= max(1, ceil(P / (I (1 + t)))) each must touch, and the share of real unit
edges that cross a sub-unit line, which sets the Sub-unit-edge bias.

The test is a pure function of the map's arrays; the move-scale probe
(mosaic.rules.probe) is attached to it afterwards.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace

import networkx as nx
import numpy as np

from mosaic import county_rule as CR
from mosaic.rules import HOUSE, WASSERMAN

# A county is exact fit (House) when it is within this of a whole number of
# districts; the flag fires when the rule set's tolerance cannot divide it.
NEAR_FIT_VARIATION = CR.DEFAULT_LEGAL_VARIATION


@dataclass(frozen=True)
class CountyRow:
    county: int
    name: str
    pop: float
    ratio: float          # P_c / I
    required: int         # floor(P_c / I)
    leftover: float       # P_c - required * I
    exact_fit: bool       # flagged: exact fit at the near-fit variation, not at t
    link: bool            # articulation point of the county graph
    short: bool           # leftover short of a district with any one neighbour
    house_class: str = ""  # House rule class (Small / Exact fit / Surplus)


@dataclass(frozen=True)
class PieceRow:
    """A rule 5 piece larger than one district."""
    name: str
    pop: float
    ratio: float          # P / I
    min_d: int            # districts it must touch at least


@dataclass(frozen=True)
class ProbeSummary:
    """The move-scale probe, as the test keeps it (see mosaic.rules.probe)."""

    n: int = 0
    attempts: int = 0
    start: str = ""
    d_perimeter: tuple = ()     # signed change in the Total Perimeter penalty
    d_violations: tuple = ()    # signed change in county violation units
    moves: dict = field(default_factory=dict)
    d_subunits: tuple = ()      # signed change in rule 5 excess (sub-units)

    def _abs(self, values) -> np.ndarray:
        return np.abs(np.asarray(values, dtype=np.float64))

    @property
    def perimeter_median(self) -> float:
        return float(np.median(self._abs(self.d_perimeter))) if self.n else 0.0

    @property
    def perimeter_p95(self) -> float:
        return (float(np.percentile(self._abs(self.d_perimeter), 95))
                if self.n else 0.0)

    @property
    def violations_median(self) -> float:
        return float(np.median(self._abs(self.d_violations))) if self.n else 0.0

    @property
    def violations_p95(self) -> float:
        return (float(np.percentile(self._abs(self.d_violations), 95))
                if self.n else 0.0)

    def total_deltas(self, w_perimeter: float, w_violation: float,
                     w_subunit: float = 0.0) -> np.ndarray:
        """|change in the total score| per sampled proposal, for these
        weights: ``w_perimeter`` per Total Perimeter penalty point,
        ``w_violation`` per county violation unit and ``w_subunit`` per unit
        of rule 5 excess."""
        dp = np.asarray(self.d_perimeter, dtype=np.float64)
        dv = np.asarray(self.d_violations, dtype=np.float64)
        total = w_perimeter * dp + w_violation * dv
        if w_subunit and len(self.d_subunits) == len(dp):
            total = total + w_subunit * np.asarray(self.d_subunits,
                                                   dtype=np.float64)
        return np.abs(total)


@dataclass(frozen=True)
class GeographyTest:
    rule_set: str
    num_districts: int
    tolerance: float
    total_pop: float
    ideal: float
    people_tol: int
    low: int
    high: int
    n_units: int
    unit_median: float
    unit_p90: float
    band_width: int
    granularity_warning: bool
    counties: tuple = ()
    total_required: int = 0
    counties_required: int = 0
    split_cap: int = 0
    split_lower_bound: int = 0
    cross_share: float = 0.0
    n_counties: int = 0
    probe: ProbeSummary | None = None
    key: str = ""
    # Rule 5, with a sub-unit column: 0 sub-units means none is loaded.
    n_subunits: int = 0
    n_pieces: int = 0
    big_pieces: tuple = ()        # PieceRow, largest first
    subunit_cross_share: float = 0.0

    # -- counts ---------------------------------------------------------------

    @property
    def exact_fit(self) -> list[CountyRow]:
        return [c for c in self.counties if c.exact_fit]

    @property
    def links(self) -> list[CountyRow]:
        return [c for c in self.counties if c.link]

    @property
    def short(self) -> list[CountyRow]:
        return [c for c in self.counties if c.short]

    @property
    def feasibility(self) -> str:
        return feasibility_line(self)

    # -- persistence -----------------------------------------------------------

    def to_json(self) -> str:
        data = asdict(self)
        data["counties"] = [asdict(c) for c in self.counties]
        data["big_pieces"] = [asdict(p) for p in self.big_pieces]
        if self.probe is not None:
            data["probe"] = {**asdict(self.probe),
                             "d_perimeter": [float(x) for x in self.probe.d_perimeter],
                             "d_violations": [float(x) for x in self.probe.d_violations],
                             "d_subunits": [float(x) for x in self.probe.d_subunits]}
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> GeographyTest:
        data = json.loads(text)
        data["counties"] = tuple(CountyRow(**c) for c in data.get("counties", ()))
        data["big_pieces"] = tuple(PieceRow(**p) for p in data.get("big_pieces", ()))
        probe = data.get("probe")
        if probe is not None:
            probe = ProbeSummary(
                n=int(probe.get("n", 0)), attempts=int(probe.get("attempts", 0)),
                start=str(probe.get("start", "")),
                d_perimeter=tuple(float(x) for x in probe.get("d_perimeter", ())),
                d_violations=tuple(float(x) for x in probe.get("d_violations", ())),
                moves=dict(probe.get("moves", {})),
                d_subunits=tuple(float(x) for x in probe.get("d_subunits", ())))
        data["probe"] = probe
        return cls(**data)

    def with_probe(self, probe: ProbeSummary | None) -> GeographyTest:
        return replace(self, probe=probe)


# ── Pieces ───────────────────────────────────────────────────────────────────

def people_tolerance(ideal: float, tolerance: float) -> int:
    """floor(I * t): the most people a district may be off ideal."""
    return int(math.floor(float(ideal) * float(tolerance) + 1e-9))


def county_graph(edge_u, edge_v, county_ids, n_counties: int) -> nx.Graph:
    """Counties as nodes, an edge wherever two counties share a unit edge.

    Every graph edge counts, virtual bridges included: an island county is
    joined to the rest of the map the same way a district through it is.
    """
    cu = np.asarray(county_ids)[np.asarray(edge_u)]
    cv = np.asarray(county_ids)[np.asarray(edge_v)]
    cross = cu != cv
    g = nx.Graph()
    g.add_nodes_from(range(int(n_counties)))
    if cross.any():
        pairs = np.unique(np.sort(np.stack([cu[cross], cv[cross]], axis=1),
                                  axis=1), axis=0)
        g.add_edges_from((int(a), int(b)) for a, b in pairs)
    return g


def link_counties(graph: nx.Graph) -> set[int]:
    """Articulation points of the county graph."""
    return {int(c) for c in nx.articulation_points(graph)}


def split_lower_bound(county_pops, ideal: float, people_tol: int) -> int:
    """sum over counties of ceil(P_c / (I + floor(I t))) - 1: a district
    holds at most I + floor(I t) people, so each county touches at least that
    many districts. Counties with no people touch none and add nothing."""
    cap = float(ideal) + float(people_tol)
    total = 0
    for p in np.asarray(county_pops, dtype=np.float64):
        if p > 0:
            total += max(0, int(math.ceil(p / cap - 1e-12)) - 1)
    return int(total)


def cross_county_share(edge_u, edge_v, county_ids, real_edge_mask=None) -> float:
    """Share of real unit edges whose two ends are in different counties.

    Works for any per-unit key: with sub-unit ids (-1 for none) it is the
    share of real edges that cross a sub-unit line."""
    cu = np.asarray(county_ids)[np.asarray(edge_u)]
    cv = np.asarray(county_ids)[np.asarray(edge_v)]
    real = (np.ones(len(cu), dtype=bool) if real_edge_mask is None
            else np.asarray(real_edge_mask, dtype=bool))
    n_real = int(real.sum())
    if n_real == 0:
        return 0.0
    return float(((cu != cv) & real).sum()) / n_real


# ── The test ────────────────────────────────────────────────────────────────

def geography_test(populations, county_ids, num_districts: int,
                   tolerance: float, *, edge_u, edge_v, real_edge_mask=None,
                   county_names=None, rule_set: str = WASSERMAN,
                   near_fit: float = NEAR_FIT_VARIATION,
                   key: str = "", subunit_ids=None,
                   subunit_names=None) -> GeographyTest:
    """Run the geography test (everything but the probe).

    ``tolerance`` is the rule set's tolerance: Wasserman's hard limit, or for
    the House rule the run's own (its legal variation is ``near_fit``).
    ``county_ids`` may be None, in which case the county parts are empty.
    ``subunit_ids`` (-1 for a unit in no sub-unit) adds rule 5's part.
    """
    k = int(num_districts)
    if k < 1:
        raise ValueError("The geography test needs at least one district.")
    pops = np.asarray(populations, dtype=np.float64)
    t = float(tolerance)
    total = float(pops.sum())
    ideal = total / k
    ptol = people_tolerance(ideal, t)
    low = int(math.ceil(ideal - ptol - 1e-9))
    high = int(math.floor(ideal + ptol + 1e-9))
    band = 2 * ptol
    median = float(np.median(pops)) if len(pops) else 0.0
    p90 = float(np.percentile(pops, 90)) if len(pops) else 0.0

    rows: list[CountyRow] = []
    total_required = counties_required = lower = 0
    cross = 0.0
    n_counties = 0
    if county_ids is not None and len(pops):
        cid = np.asarray(county_ids, dtype=np.int64)
        n_counties = int(cid.max()) + 1
        cpops = np.bincount(cid, weights=pops, minlength=n_counties)
        names = list(county_names or [])
        graph = county_graph(edge_u, edge_v, cid, n_counties)
        links = link_counties(graph)
        unreachable = {c for c, _r, _f in
                       CR.unreachable(cpops, ideal, near_fit, t)}
        kind, _need, ratio = CR.classify(cpops, ideal, near_fit)
        required = np.floor(cpops / max(ideal, 1.0)).astype(np.int64)
        leftover = cpops - required * ideal
        lower = split_lower_bound(cpops, ideal, ptol)
        cross = cross_county_share(edge_u, edge_v, cid, real_edge_mask)
        district_floor = ideal - ptol
        for c in range(n_counties):
            if cpops[c] <= 0:
                continue
            short = False
            if required[c] >= 1 and leftover[c] > 0.5 \
                    and not CR.fits(float(ratio[c]), t):
                best = max((leftover[n] for n in graph.neighbors(c)),
                           default=0.0)
                short = leftover[c] + best < district_floor
            rows.append(CountyRow(
                county=c, name=(str(names[c]) if c < len(names) else str(c)),
                pop=float(cpops[c]), ratio=float(ratio[c]),
                required=int(required[c]), leftover=float(leftover[c]),
                exact_fit=c in unreachable, link=c in links, short=bool(short),
                house_class=CR.CLASS_LABELS[int(kind[c])]))
        rows.sort(key=lambda r: (-r.pop, r.name))
        total_required = int(required.sum())
        counties_required = int((required >= 1).sum())

    n_sub = n_pieces = 0
    big: list[PieceRow] = []
    sub_cross = 0.0
    if subunit_ids is not None and rule_set == WASSERMAN and len(pops):
        from mosaic.scoring.subunit_splits import build_subunit_data
        data = build_subunit_data(subunit_ids, pops, ideal, t,
                                  county_ids=county_ids,
                                  subunit_names=subunit_names)
        if data is not None:
            n_sub = int(data.n_subunits)
            n_pieces = int(data.n_pieces)
            cn = list(county_names or [])
            for p in np.flatnonzero(data.min_d > 1):
                big.append(PieceRow(
                    name=data.piece_name(int(p), cn),
                    pop=float(data.piece_pop[p]),
                    ratio=float(data.piece_pop[p]) / max(ideal, 1.0),
                    min_d=int(data.min_d[p])))
            big.sort(key=lambda r: (-r.pop, r.name))
            sub_cross = cross_county_share(edge_u, edge_v, subunit_ids,
                                           real_edge_mask)

    return GeographyTest(
        rule_set=rule_set, num_districts=k, tolerance=t, total_pop=total,
        ideal=ideal, people_tol=ptol, low=low, high=high, n_units=len(pops),
        unit_median=median, unit_p90=p90, band_width=band,
        granularity_warning=bool(median > band),
        counties=tuple(rows), total_required=total_required,
        counties_required=counties_required, split_cap=max(0, k - 1),
        split_lower_bound=lower, cross_share=cross, n_counties=n_counties,
        key=key, n_subunits=n_sub, n_pieces=n_pieces, big_pieces=tuple(big),
        subunit_cross_share=sub_cross)


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def feasibility_line(test: GeographyTest) -> str:
    """One plain-language sentence on what the rules ask of this map."""
    if test.rule_set == HOUSE:
        exact = sum(1 for c in test.counties if c.house_class == "Exact fit")
        parts = [f"{_plural(exact, 'county is', 'counties are')} an exact "
                 f"fit for whole districts"]
        if test.exact_fit:
            parts.append(f"{_plural(len(test.exact_fit), 'cannot', 'cannot')} "
                         f"be divided at {test.tolerance * 100:g}%, so the "
                         f"rule cannot reach zero")
        return "; ".join(parts) + "."
    parts = [f"Rule 3 needs {_plural(test.total_required, 'whole district', 'whole districts')}"
             f" in {_plural(test.counties_required, 'county', 'counties')}"]
    n_exact = len(test.exact_fit)
    parts.append(f"{_plural(n_exact, 'county is', 'counties are')} exact-fit "
                 f"at this tolerance" if n_exact else
                 "no county is exact-fit at this tolerance")
    line = "; ".join(parts) + "."
    if test.split_lower_bound > test.split_cap:
        line += (f" Rule 4 cannot be met: population alone forces at least "
                 f"{test.split_lower_bound} splits against a cap of "
                 f"{test.split_cap}.")
    else:
        line += (f" Population alone forces at least "
                 f"{_plural(test.split_lower_bound, 'split', 'splits')} of the "
                 f"{test.split_cap} rule 4 allows.")
    if test.n_subunits:
        n_big = len(test.big_pieces)
        line += (f" Rule 5: {_plural(test.n_pieces, 'sub-unit piece', 'sub-unit pieces')}"
                 f", {n_big} larger than one district"
                 + (" (each may touch only the districts its size needs)."
                    if n_big else "."))
    if test.granularity_warning:
        line += (" Units are coarse for this band: single-unit flips cannot "
                 "balance populations well.")
    return line
