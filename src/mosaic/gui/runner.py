"""Algorithm execution thread for the GUI."""

import logging
import random as _random
import time
from collections import deque
from dataclasses import replace
from typing import Optional

import geopandas as gpd
import igraph as ig
import networkx as nx
import numpy as np

from mosaic import collinearity as CL
from mosaic import county_rule as CR
from mosaic import perf as PF
from mosaic import reanchor as RA
from mosaic import rules as RS
from mosaic.graph import (
    build_adjacency_graph,
    get_cache_path,
    load_cached_graph,
    nx_to_igraph,
    save_cached_graph,
)
from mosaic.gui.state import AlgorithmStatus, SharedState
from mosaic.history import (
    EFFECTIVE_OBJECTIVES,
    RULE_LIMIT,
    RULE_V,
    SCORE,
    influence_series,
    steer_weight_series,
)
from mosaic.io.inspect import ShapefileConfig, ShapefileInspection, inspect_shapefile
from mosaic.paths import output_dir
from mosaic.recom import create_initial_partition
from mosaic.recom import repair as RP
from mosaic.recom.annealing import (
    accept_proposal,
    cool_temperature,
    init_annealing,
    relaunch_temperature,
)
from mosaic.recom.flip import flip_rate_curve, flip_step_ig
from mosaic.recom.partition import create_compliant_partition
from mosaic.recom.recombination import GraphContext, recom_step_ig, recom_step_ig_n3
from mosaic.rules import HOUSE as RULES_HOUSE
from mosaic.rules import compliance as RC
from mosaic.scoring import score_plan
from mosaic.scoring import trend as TR
from mosaic.scoring.alignment import AlignmentData, alignment_ceiling_for_config
from mosaic.scoring.cache import (
    get_pp_cache_path,
    load_cached_pp_data,
    save_cached_pp_data,
)
from mosaic.scoring.community_congruence import (
    CommunityCongruenceData,
    precompute_community_congruence_data,
)
from mosaic.scoring.compactness_cache import CompactnessCache
from mosaic.scoring.minority_cohesion import (
    MinorityCohesionData,
    precompute_minority_cohesion_data,
)
from mosaic.scoring.opportunity import (
    config_targets,
    opportunity_targets,
    precompute_opportunity_coords,
    warm_opportunity_geo,
)
from mosaic.scoring.precompute import (
    PPData,
    precompute_county_data,
    precompute_pp_data,
)
from mosaic.scoring.reock import ReockData, precompute_reock_data
from mosaic.scoring.subunit_splits import (
    SubunitCache,
    build_subunit_data,
    parse_subunits,
)
from mosaic.scoring.terms import (
    penalties,
    plan_terms,
    readers,
    term_weights,
    with_weights,
)
from mosaic.scoring.total_perimeter import (
    PerimeterCache,
    build_perimeter_data,
    crs_units_to_km,
    cut_length,
)

logging.getLogger("mosaic").addHandler(logging.NullHandler())
log = logging.getLogger("mosaic")

# Defaults match engine.py / MosaicPy's GUI; not exposed as sliders today.
_FLIP_STEEPNESS = 9.5

# Rolling window size for acceptance rate chart
_ACCEPTANCE_WINDOW = 200

# Tolerance Ratchet: over [_RATCHET_RAMP_START, 1.0] of the run the active
# population tolerance drifts linearly from the user's map-wide tolerance down
# to _RATCHET_FLOOR. The floor is clamped to the start so a freakishly low
# preset never gets loosened (effective_floor = min(floor, start)).
_RATCHET_FLOOR = 0.0025        # 0.25%
_RATCHET_RAMP_START = 0.33     # ramp begins at the 33% mark


def ratchet_ceiling(progress: float, start_tol: float, floor: float,
                    ramp_start: float = _RATCHET_RAMP_START,
                    ramp_end: float = 1.0) -> float:
    """Scheduled population-tolerance ceiling at a given run progress [0, 1].

    Flat at start_tol until ``ramp_start``, then linear down to floor at
    ``ramp_end`` (the end of the run by default), and flat at floor after.
    Callers clamp floor to start_tol (min) so the schedule is monotonically
    non-increasing and never loosens a tight preset. A rule set's staged
    start moves the window: it has to reach its own tolerance early.
    """
    if progress <= ramp_start:
        return start_tol
    frac = (progress - ramp_start) / max(ramp_end - ramp_start, 1e-9)
    return start_tol + (floor - start_tol) * min(frac, 1.0)


def ratchet_step(
    active_tol: float,
    progress: float,
    start_tol: float,
    floor: float,
    map_max_dev: float,
    ramp_start: float = _RATCHET_RAMP_START,
    ramp_end: float = 1.0,
) -> float:
    """Next hard tolerance for one eligible ratchet point (all fractions).

    Drops active_tol down to hug the map's achieved deviation, floored by the
    scheduled soft ceiling: target = max(soft_ceiling, map_max_dev). Bounded by
    min(active_tol, target) so it only ever tightens. Because the soft ceiling
    floors the result, the hard value can sit above it (e.g. soft 1.4%, map
    1.7% -> 1.7%) instead of snapping to the schedule and stranding the map.
    """
    soft = ratchet_ceiling(progress, start_tol, floor, ramp_start, ramp_end)
    return min(active_tol, max(soft, map_max_dev))


# Collinearity log: how long an epoch is. Long enough that a covariance over
# ~20 penalties is estimated rather than guessed at (500 proposals is the
# floor), and about a hundred epochs over a long run, so the log reads as a
# story about the run rather than as one number per run.
_EPOCH_MIN = 500
_EPOCH_DIVISOR = 100


def epoch_length(max_iterations: int) -> int:
    """How many iterations one collinearity epoch spans."""
    return max(_EPOCH_MIN, int(max_iterations) // _EPOCH_DIVISOR)


def _build_score_breakdown(ps, cfg) -> dict:
    """Return {metric_name: weighted contribution to the total} for non-zero
    contributors, in _CONTRIB_BAR_METRICS order.

    Raw weighted values, not percentages. Every component is a 0-floored penalty,
    so these sum to ps.total and the shares the Score Contributors panel derives
    from them sum to exactly 100 over the bars it draws.

    The terms, and the directional penalties re-derived from the raw values
    PlanScore stores, come from ``mosaic.scoring.terms``; this only names and
    weights them.
    """
    if ps.total <= 0:
        return {}
    return {t.label: t.contribution for t in plan_terms(ps, cfg)
            if t.contribution > 0}


# Shown when the loaded map's coordinates are in degrees.
CRS_PERIMETER_WARNING = ("Geographic CRS (degrees): perimeter scores need a "
                         "projected CRS")


class ProposalCaches:
    """The per-proposal score caches of one run, proposed and accepted together.

    Compactness (Polsby-Popper + Reock), Total Perimeter and the Wasserman
    rule 5 sub-unit counts each track the accepted plan and rebuild only what
    a proposal changed. ``propose`` puts their values into the score_plan
    kwargs; ``accept`` commits the last proposal. A rejected proposal is
    simply never accepted.
    """

    def __init__(self, compactness=None, perimeter=None, subunits=None):
        self.compactness = compactness
        self.perimeter = perimeter
        self.subunits = subunits
        self._pending = (None, None, None)

    def seed(self, skw: dict) -> None:
        if self.compactness is not None:
            cur = self.compactness.current
            skw["_compactness_scores"] = (cur.pp_score, cur.reock_score)
        if self.perimeter is not None:
            skw["_perimeter_cut"] = self.perimeter.current.cut_length
        if self.subunits is not None:
            cur = self.subunits.current
            skw["_subunit_counts"] = (cur.excess, cur.split_pieces)

    def propose(self, assignment, skw: dict) -> None:
        c = p = s = None
        if self.compactness is not None:
            c = self.compactness.propose(assignment)
            skw["_compactness_scores"] = (c.pp_score, c.reock_score)
        if self.perimeter is not None:
            p = self.perimeter.propose(assignment)
            skw["_perimeter_cut"] = p.cut_length
        if self.subunits is not None:
            s = self.subunits.propose(assignment)
            skw["_subunit_counts"] = (s.excess, s.split_pieces)
        self._pending = (c, p, s)

    def accept(self) -> None:
        c, p, s = self._pending
        if c is not None:
            self.compactness.accept(c)
        if p is not None:
            self.perimeter.accept(p)
        if s is not None:
            self.subunits.accept(s)
        self._pending = (None, None, None)


class AlgorithmRunner:
    """Runs ReCom + annealing on a background thread; writes progress to SharedState."""

    def __init__(self, state: SharedState):
        self.state = state
        self.gdf: Optional[gpd.GeoDataFrame] = None
        self.graph: Optional[nx.Graph] = None
        self.graph_ig: Optional[ig.Graph] = None
        self.graph_ctx: Optional[GraphContext] = None
        self.populations: Optional[np.ndarray] = None
        self.county_array: Optional[np.ndarray] = None
        self.county_pops: Optional[np.ndarray] = None
        self.county_names: Optional[list] = None    # by county index
        # Sub-units (cities / towns), Wasserman rule 5: index per unit, -1
        # for a unit in no sub-unit, with the flag kept beside it.
        self.subunit_array: Optional[np.ndarray] = None
        self.subunit_none: Optional[np.ndarray] = None
        self.subunit_names: Optional[list] = None   # by sub-unit index
        self.pp_data: Optional[PPData] = None
        self.reock_data: Optional[ReockData] = None
        self.perimeter_data = None          # Total Perimeter edge lengths
        self.crs_warning: str = ""          # load-time note about the CRS
        # Total Perimeter's reference: the starting plan's cut length, fixed
        # at run start and reused when the run is reweighted.
        self._perimeter_ref: Optional[float] = None
        self.opportunity_coords = None
        self.alignment_data: Optional[AlignmentData] = None
        self.election_arrays: list[tuple[np.ndarray, np.ndarray]] = []
        # Year of each election, parallel to election_arrays (None = unknown).
        self.election_years: list[Optional[int]] = []
        self.vap_data: Optional[dict] = None
        self.minority_cohesion_data: Optional[MinorityCohesionData] = None
        self.community_congruence_data: Optional[CommunityCongruenceData] = None
        self.id_col_name: str = "precinct_id"

        # Holds the ShapefileInspection until the user confirms in the dialog
        self._pending_inspection: Optional[ShapefileInspection] = None

    # ── Phase 1: Inspect ─────────────────────────────────────────────────────

    def _set_race_applicable(self, score_id: str, ok: bool) -> None:
        """Record whether a demographic score has anything to measure here.

        Each returns its best value when it does not, so the GUI has to read this
        rather than the score itself to tell "nothing applicable" from "perfect".
        """
        flags = dict(self.state.race_score_applicable)
        flags[score_id] = ok
        self.state.race_score_applicable = flags

    def start_inspection(self, path: str) -> None:
        """
        Read the shapefile and collect column statistics (fast — no graph build).
        Signals state.shp_inspect_ready when done so the GUI can show the dialog.
        """
        self.state.update(
            status=AlgorithmStatus.LOADING,
            status_message="Reading shapefile...",
            shapefile_path=path,
        )
        try:
            insp = inspect_shapefile(path)
        except Exception as exc:
            # Without this catch the thread dies silently and the GUI sits on
            # "Reading shapefile..." forever.
            import sys as _sys

            from mosaic.crash import write_crash_log
            crash_path = write_crash_log(
                exc, context={"phase": "start_inspection", "shapefile": path}
            )
            log.error(f"start_inspection error: {exc}", exc_info=True)
            print(
                f"\n[mosaic] Could not read shapefile {path}\n"
                f"        {type(exc).__name__}: {exc}\n"
                f"        Log: {crash_path}\n",
                file=_sys.stderr,
            )
            self.state.update(
                status=AlgorithmStatus.ERROR,
                error_message=(
                    f"Could not read shapefile.\n"
                    f"{type(exc).__name__}: {exc}\n"
                    f"Log: {crash_path}"
                ),
                status_message=f"Read failed: {type(exc).__name__} - see crash log",
            )
            return
        self._pending_inspection = insp

        if insp.load_error:
            self.state.update(
                status=AlgorithmStatus.ERROR,
                error_message=f"Could not read shapefile: {insp.load_error}",
                status_message="Read failed - see error panel",
            )
        else:
            log.info(f"Inspected {path}: {insp.n_precincts} precincts, "
                     f"{len(insp.columns)} columns")
            self.state.update(
                status=AlgorithmStatus.IDLE,
                status_message=f"Inspected - {insp.n_precincts:,} precincts found",
                shp_inspect_ready=True,
            )

    # ── Phase 2: Complete load ────────────────────────────────────────────────

    def complete_load(self, inspection: ShapefileInspection, config: ShapefileConfig) -> bool:
        """
        Build the adjacency graph using the user-confirmed column assignments.
        Uses the GDF already loaded during inspection — no second file read.
        """
        self.state.update(
            status=AlgorithmStatus.LOADING,
            status_message="Loading data...",
        )
        try:
            gdf = inspection.gdf
            self.gdf = gdf
            self.id_col_name = config.id_col

            # Population
            pop_series = gdf[config.pop_col]
            if pop_series.isna().any():
                n_null = int(pop_series.isna().sum())
                log.warning(f"Population column '{config.pop_col}' has "
                            f"{n_null} null value(s) - converted to 0")
                pop_series = pop_series.fillna(0)
            self.populations = pop_series.values.astype(np.int64)

            # County array
            if config.county_col and config.county_col in gdf.columns:
                vals = gdf[config.county_col].values
                names, ids = np.unique(vals, return_inverse=True)
                self.county_array = ids.astype(np.int32)
                self.county_names = [str(name) for name in names]
                n_counties = int(ids.max()) + 1
                self.county_pops = np.bincount(
                    self.county_array,
                    weights=self.populations.astype(np.float64),
                    minlength=n_counties,
                )
                log.info(f"County col '{config.county_col}': {n_counties} unique counties")
            else:
                self.county_array = None
                self.county_pops = None
                self.county_names = None

            # Sub-unit array: stored like the county array, -1 = "none"
            self.subunit_array = self.subunit_none = self.subunit_names = None
            sub_col = getattr(config, "subunit_col", None)
            if sub_col and sub_col in gdf.columns:
                name_col = getattr(config, "subunit_name_col", None)
                ids, labels = parse_subunits(
                    gdf[sub_col].values,
                    gdf[name_col].values if name_col and name_col in gdf.columns
                    else None)
                if (ids >= 0).any():
                    self.subunit_array = ids
                    self.subunit_none = ids < 0
                    self.subunit_names = labels
                    log.info(f"Sub-unit col '{sub_col}': {len(labels)} sub-units, "
                             f"{int(self.subunit_none.sum()):,} units in none")
                else:
                    log.warning(f"Sub-unit column '{sub_col}' has no sub-unit "
                                "values (every unit reads as none); rule 5 is off")

            # Election arrays
            self.election_arrays = []
            self.election_years = []
            _years = list(getattr(config, "election_years", None) or [])
            for _ei, (dem_col, gop_col) in enumerate(config.elections):
                if dem_col in gdf.columns and gop_col in gdf.columns:
                    dem_s = gdf[dem_col]
                    gop_s = gdf[gop_col]
                    for col_name, s in ((dem_col, dem_s), (gop_col, gop_s)):
                        if s.isna().any():
                            n_null = int(s.isna().sum())
                            log.warning(
                                f"Election column '{col_name}' has "
                                f"{n_null} null value(s) - converted to 0")
                    dem_s = dem_s.fillna(0)
                    gop_s = gop_s.fillna(0)
                    dem = dem_s.values.astype(np.int64)
                    gop = gop_s.values.astype(np.int64)
                    self.election_arrays.append((dem, gop))
                    _year = _years[_ei] if _ei < len(_years) else None
                    self.election_years.append(
                        int(_year) if _year is not None else None)
                    log.info(f"Election: {dem_col}/{gop_col}"
                             f"{f' ({_year})' if _year is not None else ''} - "
                             f"D:{dem.sum():,}  R:{gop.sum():,}")
            if len(self.election_arrays) == 2 and self.election_roles() is None:
                log.warning("Two elections loaded without two different "
                            "years: trend projection is unavailable and the "
                            "first election is used.")

            # Demographic-universe arrays for the demographic scores, built from the user's
            # confirmed selection (config.demographics = {group: col}). Needs
            # "total" + >=1 group, else the scores stay unavailable. Unselected
            # groups are zero-filled -- they auto-resolve to N/A in the scores.
            # TODO(v2): prune absent groups instead of zero-filling. "white" is
            # map-overlay only and never scored: the user's confirmed column if
            # given, else a detected one, else the remainder (total - races).
            from mosaic.io.validate import check_demographics
            self.vap_data = None
            self.state.race_groups_provided = []
            self.state.race_warnings = []
            demo = getattr(config, "demographics", None) or {}
            races = [g for g in ("black", "latino", "asian") if demo.get(g) in gdf.columns]
            if demo.get("total") in gdf.columns and races:
                def _col(c):
                    s = gdf[c]
                    if s.isna().any():
                        log.warning(f"Demographic column '{c}' has {int(s.isna().sum())} "
                                    f"null value(s) - converted to 0")
                    return s.fillna(0).values.astype(np.int64)
                total = _col(demo["total"])
                vd = {"total": total}
                for g in ("black", "latino", "asian"):
                    vd[g] = _col(demo[g]) if demo.get(g) in gdf.columns else np.zeros_like(total)
                white_col = (demo.get("white")
                             or (getattr(inspection, "hint_race", None) or {}).get("white"))
                vd["white"] = (_col(white_col) if white_col in gdf.columns
                               else np.maximum(total - vd["black"] - vd["latino"] - vd["asian"], 0))
                self.vap_data = vd
                # Which groups the user actually gave a column. An unselected
                # group is zero-filled, so without this the score cannot tell
                # "no data" from "too few people here".
                self.state.race_groups_provided = list(races)
                log.info(f"Demographics: total={demo['total']} races={'/'.join(races)} - "
                         f"demographic total {int(total.sum()):,}")
                _, _demo_warn = check_demographics(
                    inspection, demo, pop_col=config.pop_col,
                    vote_cols=config.elections)
                for _w in _demo_warn:
                    log.warning(f"Demographics: {_w}")
                self.state.race_warnings = list(_demo_warn)

            n = len(gdf)
            log.info(f"Loaded {n} precincts, total pop: {self.populations.sum():,}")
            # Opening from Recent skips the column dialog, so surface any
            # demographic warning in the status message.
            _msg = f"Loaded {n:,} precincts"
            if self.state.race_warnings:
                _msg += f" - {self.state.race_warnings[0]}"
            self.state.update(
                num_precincts=n,
                total_population=int(self.populations.sum()),
                status_message=_msg,
            )

            # Load or build adjacency graph
            cache_path = get_cache_path(inspection.path)
            self.graph = load_cached_graph(
                cache_path, inspection.path, gdf,
                populations=self.populations, county_ids=self.county_array,
            )

            if self.graph is not None:
                log.info(f"Cached graph: {self.graph.number_of_nodes()} nodes, "
                         f"{self.graph.number_of_edges()} edges")
                self.state.update(
                    status_message=f"Loaded cached graph "
                                   f"({self.graph.number_of_edges():,} edges)",
                )
            else:
                log.info("Building adjacency graph from scratch...")
                self.state.update(
                    status=AlgorithmStatus.BUILDING_GRAPH,
                    status_message="Building adjacency graph...",
                )
                self.graph = build_adjacency_graph(
                    gdf, populations=self.populations, county_ids=self.county_array,
                )
                save_cached_graph(self.graph, cache_path, inspection.path)
                log.info(f"Built graph: {self.graph.number_of_nodes()} nodes, "
                         f"{self.graph.number_of_edges()} edges")
                self.state.update(
                    status_message=f"Built graph ({self.graph.number_of_edges():,} edges)",
                )

            from mosaic.io.validate import check_connectivity
            conn_issues = check_connectivity(self.graph)
            if conn_issues:
                msg = conn_issues[0]
                log.error(msg)
                self.state.update(
                    status=AlgorithmStatus.ERROR,
                    error_message=msg,
                    status_message=(msg[:80] + "...") if len(msg) > 80 else msg,
                )
                return False

            self.graph_ig = nx_to_igraph(self.graph)
            self.graph_ctx = GraphContext(self.graph_ig)

            # Neighborhood Severance weights are built at RUN start, not here:
            # the unavoidable-split allowance needs ideal_pop and district count,
            # which are only known once the user starts a run.

            # Geometry data for Polsby-Popper: try cache first, recompute on miss.
            pp_cache_path = get_pp_cache_path(inspection.path)
            self.pp_data = load_cached_pp_data(
                pp_cache_path,
                inspection.path,
                n_precincts=n,
                n_edges=self.graph.number_of_edges(),
                edges=list(self.graph.edges()),
            )
            if self.pp_data is not None:
                log.info(f"Loaded cached PP geometry from {pp_cache_path}")
                self.state.update(status_message="Loaded cached geometry data")
            else:
                self.state.update(status_message="Precomputing geometry data...")
                self.pp_data = precompute_pp_data(gdf, self.graph)
                if self.pp_data is not None:
                    save_cached_pp_data(self.pp_data, pp_cache_path, inspection.path)
                    log.info(f"Saved PP geometry cache to {pp_cache_path}")

            # Total Perimeter reuses the PP edge lengths in the run's edge order.
            self.perimeter_data = None
            self.crs_warning = ""
            if self.pp_data is not None:
                self.perimeter_data = build_perimeter_data(
                    self.pp_data, self.graph_ctx.edge_u, self.graph_ctx.edge_v,
                    self.graph_ctx.real_edge_mask,
                    units_to_km=crs_units_to_km(gdf.crs))
            if gdf.crs is not None and gdf.crs.is_geographic:
                # Not reprojected: the scores read the map as it was given.
                self.crs_warning = CRS_PERIMETER_WARNING
                log.warning(f"{self.crs_warning}. Perimeters are in degrees.")

            # Reock directional-extrema precompute (not cached — fast enough to recompute)
            self.reock_data = precompute_reock_data(gdf)
            self.opportunity_coords = precompute_opportunity_coords(gdf)

            n_edges = self.graph.number_of_edges()
            log.info(f"Load complete: {n} precincts, {n_edges} edges")
            _ready = f"Ready ({n_edges:,} edges)"
            if self.crs_warning:
                _ready += f" - {self.crs_warning}"
            self.state.update(
                status=AlgorithmStatus.IDLE,
                status_message=_ready,
                gdf_ready=True,
            )
            return True

        except Exception as e:
            import sys as _sys

            from mosaic.crash import write_crash_log
            shp = str(getattr(inspection, "path", "?"))
            crash_path = write_crash_log(
                e,
                context={"phase": "complete_load", "shapefile": shp},
            )
            log.error(f"complete_load error: {e}", exc_info=True)
            print(
                f"\n[mosaic] Failed to load {shp}\n"
                f"        {type(e).__name__}: {e}\n"
                f"        Log: {crash_path}\n",
                file=_sys.stderr,
            )
            self.state.update(
                status=AlgorithmStatus.ERROR,
                error_message=(
                    f"{type(e).__name__}: {e}\n"
                    f"Log: {crash_path}"
                ),
                status_message=f"Load failed: {type(e).__name__} — see crash log",
            )
            return False

    # ── Algorithm ─────────────────────────────────────────────────────────────

    def election_roles(self) -> Optional[tuple[int, int]]:
        """(older, newer) indices into election_arrays when two elections
        with different years are loaded; None otherwise."""
        if len(self.election_arrays) != 2:
            return None
        return TR.election_order(self.election_years)

    def primary_election(self):
        """The (dem, gop) votes a single-election reader should use: the
        newer of two, else the first, else (None, None)."""
        if not self.election_arrays:
            return None, None
        roles = self.election_roles()
        return self.election_arrays[roles[1] if roles else 0]

    def election_named(self, which: str):
        """(dem, gop) for "older" or "newer"; the primary election when
        there is no such distinction."""
        roles = self.election_roles()
        if roles is None:
            return self.primary_election()
        return self.election_arrays[roles[0] if which == "older" else roles[1]]

    def trend_data(self, score_config=None):
        """Projection constants for these Trend settings, or None without
        two dated elections. Ignores ``trend_enabled``; score_kwargs applies it."""
        if self.election_roles() is None:
            return None
        cfg = score_config if score_config is not None else self.state.score_config
        return TR.trend_from_config(cfg, self.election_arrays, self.election_years)

    def subunit_data(self, num_districts: int, tolerance: float):
        """Wasserman rule 5's per-run constants, or None without a sub-unit
        column. ``tolerance`` is the t in min_d = max(1, ceil(P / (I (1 +
        t)))): rule 2's limit when the Wasserman rule set is running."""
        if self.subunit_array is None or self.populations is None:
            return None
        ideal = float(self.populations.sum()) / max(1, int(num_districts))
        return build_subunit_data(
            self.subunit_array, self.populations, ideal, tolerance,
            county_ids=self.county_array, subunit_names=self.subunit_names)

    def score_kwargs(self, num_districts: int, tolerance: float, score_config=None,
                     subunit_tolerance: float | None = None) -> dict:
        """Prepare score_plan inputs for this map and district count.

        Call after per-run minority-cohesion and community-congruence
        precomputation. County constants are computed for the supplied tolerance.
        ``subunit_tolerance`` is rule 5's t (default: ``tolerance``).
        """
        ideal_pop = self.populations.sum() / num_districts
        _cfg = score_config if score_config is not None else self.state.score_config
        # One election, or the newer of two (its tallies are the turnout weights).
        _dem, _gop = self.primary_election()
        # County constants once per run; scoring uses the fixed map-wide
        # tolerance (not the ratchet's), so they hold for the whole run.
        county_data = (
            precompute_county_data(
                self.county_array, self.populations, ideal_pop, tolerance,
            )
            if self.county_array is not None
            else None
        )
        _sub_w = getattr(_cfg, "weight_wasserman_subunits", 0.0)
        subunit_data = (self.subunit_data(
            num_districts, tolerance if subunit_tolerance is None
            else subunit_tolerance) if _sub_w else None)
        return dict(
            subunit_data=subunit_data,
            county_ids=self.county_array,
            county_data=county_data,
            populations=self.populations,
            ideal_pop=ideal_pop,
            tolerance=tolerance,
            pp_data=self.pp_data,
            reock_data=self.reock_data,
            perimeter_data=self.perimeter_data,
            alignment_data=self.alignment_data,
            alignment_ceiling=alignment_ceiling_for_config(
                self.alignment_data, _cfg,
                self.populations, num_districts, tolerance, _dem, _gop,
            ),
            n_districts=num_districts,
            dem_votes=_dem,
            gop_votes=_gop,
            trend=(self.trend_data(_cfg)
                   if getattr(_cfg, "trend_enabled", True) else None),
            real_edge_mask=self.graph_ctx.real_edge_mask,
            vap_data=self.vap_data,
            minority_cohesion_data=self.minority_cohesion_data,
            community_congruence_data=self.community_congruence_data,
            opportunity_coords=self.opportunity_coords,
        )

    def _prepare_scoring(self, score_config, assignment, perimeter_ref=None):
        """Everything that depends on ``score_config`` and feeds ``score_plan``.

        Returns ``(score_plan kwargs, ProposalCaches or None)``. One place
        builds all of it, because it is built twice: at run start, and again
        whenever the running chain is handed new weights. A reweight that
        rebuilt only some of this would score the new objective with the old
        preparation -- an Electoral Opportunity weight switched on with no
        warmed geography, a Compactness weight switched on with no cache.

        The district count and the map-wide tolerance come from shared state,
        which nothing may change while a run is in flight (the interface locks
        both), so a reweight reads the same values the run started with.

        ``assignment`` is the plan the compactness cache starts from: the cache
        tracks changes against an accepted plan, so re-scoring a different plan
        needs its own.

        ``perimeter_ref`` is Total Perimeter's starting-plan reference. None
        anchors it to ``assignment`` (a run starting, whether from scratch,
        Fine Tune or Start from Plan) and remembers it; a reweight or a
        re-score passes the remembered one so the units do not move mid-run.
        """
        num_districts, tolerance, ratchet_mode, rule_set = self.state.get(
            "num_districts", "pop_tolerance", "tolerance_ratchet_mode",
            "rule_set")

        # Electoral Opportunity geography (smart targets): a local-pool sweep over
        # the whole state. Memoised, but it would otherwise run inside the first
        # scored proposal and look like a stall, so warm it here where the status
        # line can name it. Seconds on a large state; nothing per-iteration.
        if self.vap_data is not None and score_config.weight_representation:
            _smart = bool(score_config.opportunity_smart_targets
                          and self.opportunity_coords is not None)
            _geo_kw = dict(
                midpoint=score_config.opportunity_midpoint,
                steepness=score_config.opportunity_steepness,
                solid=score_config.opportunity_solid,
                coords=self.opportunity_coords if _smart else None,
                smart_targets=_smart,
                targets=config_targets(score_config),
            )
            if _smart:
                self.state.update(status_message="Computing smart targets...")
            _t0 = time.perf_counter()
            warm_opportunity_geo(self.vap_data, num_districts, **_geo_kw)
            if _smart:
                log.info("Smart Targets computed in "
                         f"{time.perf_counter() - _t0:.1f}s")
            # Constant for as long as the scoring is: the settings popup reads
            # this instead of tracking per-iteration ratings.
            _targets = opportunity_targets(self.vap_data, num_districts, **_geo_kw)
            self.state.opportunity_targets = _targets
            # A manual target is a statement that the group is to be scored,
            # so it stands in for the heuristic gate here as it does in the
            # score itself.
            self._set_race_applicable(
                "representation",
                any(t["target"] >= 1 and (t["feasible"] or t["manual"])
                    for t in _targets.values()),
            )

        # Rule 5's min_d uses rule 2's limit while the Wasserman rule set runs
        # (a staged start begins looser, but the rule is the rule's).
        _sub_tol = (rule_set.tolerance if rule_set is not None
                    and rule_set.key == RS.WASSERMAN else tolerance)
        skw = self.score_kwargs(num_districts, tolerance, score_config,
                                subunit_tolerance=_sub_tol)
        if self.vap_data is not None and score_config.weight_representation:
            from mosaic.scoring.opportunity import _get_prep

            # Match score_plan's exact input convention.
            skw["_opportunity_prep"] = _get_prep(
                self.vap_data, num_districts, score_config.opportunity_midpoint,
                score_config.opportunity_steepness, score_config.opportunity_solid,
                coords=self.opportunity_coords,
                smart_targets=score_config.opportunity_smart_targets,
                targets=config_targets(score_config))

        # With the Tolerance Ratchet on, pop-deviation components are forced so
        # pop_dev_max is available regardless of the deviation score's weight.
        # A rule set's staged start runs the ratchet whatever its setting.
        if ((ratchet_mode or "off") in ("standard", "strict")
                or (rule_set is not None and rule_set.staged)):
            skw["force_pop_components"] = True

        # Both compactness components share one ordered affected-region scan.
        # A proposal owns its new buffers; rejection leaves the accepted cache
        # unchanged.
        compactness = None
        if (self.pp_data is not None and self.reock_data is not None
                and (score_config.weight_polsby_popper
                     or score_config.weight_holistic_compactness)
                and (score_config.weight_reock
                     or score_config.weight_holistic_compactness)):
            compactness = CompactnessCache(assignment, num_districts,
                                           self.pp_data, self.reock_data)

        # Total Perimeter: the reference is the starting plan's interior line
        # length; proposals adjust the accepted cut length by changed edges.
        perimeter = None
        if self.perimeter_data is not None:
            if perimeter_ref is None:
                perimeter_ref = cut_length(assignment, self.perimeter_data)
                self._perimeter_ref = perimeter_ref
            skw["perimeter_ref"] = perimeter_ref
            if score_config.weight_total_perimeter:
                perimeter = PerimeterCache(assignment, self.perimeter_data)

        # Rule 5: per-(piece, district) populations, adjusted for moved units.
        subunits = None
        if skw.get("subunit_data") is not None \
                and score_config.weight_wasserman_subunits:
            subunits = SubunitCache(assignment, skw["subunit_data"],
                                    num_districts, self.populations)

        if compactness is None and perimeter is None and subunits is None:
            return skw, None
        cache = ProposalCaches(compactness, perimeter, subunits)
        cache.seed(skw)
        return skw, cache

    def _open_epoch_csv(self, terms, stamp: str | None = None) -> "CL.EpochCsv":
        """The run's collinearity log, one row per epoch.

        Named for when the run started, under ``output/run_logs``, so a run's
        log sits beside the exports of the plan it produced and nothing
        overwrites a previous run. A file that cannot be created is not worth
        a failed run: the log says so and the writer becomes a no-op, which is
        what ``EpochCsv.write`` does before ``open``.

        ``stamp`` is shared with the run's performance log, so the two files
        of one run sort together and name each other.
        """
        stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
        path = output_dir() / "run_logs" / f"{stamp}_collinearity.csv"
        writer = CL.EpochCsv(path=path, terms=tuple(terms))
        try:
            writer.open()
        except OSError as exc:
            log.warning("Could not write the collinearity log to %s: %s",
                        path, exc)
            return CL.EpochCsv(path="", terms=tuple(terms))
        return writer

    def compliance_evaluator(self, rule_set, num_districts: int):
        """A ComplianceEvaluator for ``rule_set`` (a RuleSetRun) on the
        loaded map, or None without a map.

        The run checks every plan it accepts with one; the interface checks
        the plan on screen with another, built the same way, so the card
        reads the same whichever one it shows.
        """
        if self.populations is None or self.graph_ctx is None or not num_districts:
            return None
        ctx = self.graph_ctx
        return RC.ComplianceEvaluator(
            rule_set.key, self.populations, num_districts, rule_set.tolerance,
            county_ids=self.county_array, county_names=self.county_names,
            perimeter_data=self.perimeter_data,
            edge_u=ctx.edge_u, edge_v=ctx.edge_v,
            subunit_ids=self.subunit_array,
            subunit_names=self.subunit_names,
            rule5_allowed=getattr(rule_set, "rule5_allowed", 0))

    def _perf_meta(self, base_config, annealing_config, **run) -> dict:
        """The run's settings, for the performance log's sidecar.

        Everything someone reading a slow run's log needs in order to know
        what run it was, without the interface in front of them.
        """
        county = self.county_array
        return {
            "shapefile": self.state.shapefile_path,
            "precincts": int(len(self.populations)),
            "counties": (int(len(np.unique(county)))
                         if county is not None else None),
            "edges": int(self.graph_ctx.n_edges),
            **run,
            "annealing": dict(vars(annealing_config)),
            "scores": term_weights(base_config),
            **PF.environment(),
            "gui_render": PF.GUI.render,
        }

    def run_algorithm(self):
        """Main ReCom + annealing loop."""
        if self.graph is None or self.populations is None or self.graph_ctx is None:
            self.state.update(status=AlgorithmStatus.ERROR, error_message="No shapefile loaded")
            return

        (num_districts, tolerance, max_iterations, seed,
         score_config, annealing_config,
         county_bias_enabled, county_bias,
         n3_probability, n3_max_attempts_per_stage,
         flip_enabled, flip_midpoint,
         tolerance_ratchet_mode,
         reanchor_mode, reanchor_gamma, reanchor_clamp, reanchor_damping,
         rule_config, rule_set,
         hot_start_assignment, locked_districts) = self.state.get(
            "num_districts", "pop_tolerance", "max_iterations", "seed",
            "score_config", "annealing_config",
            "county_bias_enabled", "county_bias",
            "n3_probability", "n3_max_attempts_per_stage",
            "flip_enabled", "flip_midpoint",
            "tolerance_ratchet_mode",
            "reanchor_mode", "reanchor_gamma", "reanchor_clamp",
            "reanchor_damping",
            "county_rule",
            "rule_set",
            "hot_start_assignment",
            "hot_start_locked_districts",
        )

        # If user supplied a seed, seed BOTH RNGs the algorithm touches:
        # np.random (tree weights, recom edge picks) and Python's random
        # (annealing Metropolis accept). seed=None (GUI value 0) means
        # "fresh random run" -- leave RNG state alone so reruns differ.
        if seed is not None:
            np.random.seed(seed)
            _random.seed(seed)
            log.info(f"Run seed: {seed}")
        else:
            log.info("Run seed: random (no seed set)")

        # ── The two configs ──────────────────────────────────────────────
        # base_config is the weights the user set: what the best plan, the
        # score on screen and the Score chart are judged on, and what a
        # re-anchor measures its band against. steer_config is what the
        # chain accepts proposals on. Off -- the default, and what Mosaic has
        # always done -- they are the same object, and `_base_total` below
        # short-circuits to score_plan's own number, so an "off" run is the
        # run it always was down to the last bit.
        base_config = score_config
        steer_config = score_config
        reanchor_mode = reanchor_mode if reanchor_mode in RA.MODES else "off"
        if reanchor_mode != "off":
            log.info(
                "Re-anchoring weights (%s): gamma=%.2f, within "
                "[1/%.1f, %.1f] of the weights you set, settling %.2f per "
                "epoch, until %.0f%% of the run. Your weights still decide "
                "the best plan.",
                reanchor_mode, reanchor_gamma, reanchor_clamp, reanchor_clamp,
                reanchor_damping, annealing_config.guide_fraction * 100.0)

        def _base_total(ps) -> float:
            """One plan's total under the user's own weights.

            From the same PlanScore the chain already has: only the weights
            differ between the two totals, and a penalty does not depend on
            what the total charges for it. With re-anchoring off the two
            configs are one object, so this is score_plan's own number rather
            than a re-summation of it -- which is what keeps an "off" run
            bit-identical.
            """
            if steer_config is base_config:
                return ps.total
            return sum(term.contribution
                       for term in plan_terms(ps, base_config))

        ideal_pop = self.populations.sum() / num_districts
        ctx = self.graph_ctx
        tree_mode, = self.state.get("tree_mode")
        if tree_mode not in ("compiled", "fast"):
            self.state.update(status=AlgorithmStatus.ERROR,
                              error_message=f"Unknown tree mode: {tree_mode}")
            return
        ctx.scratch.tree_mode = tree_mode
        log.info("Tree mode: %s", tree_mode)
        effective_bias = county_bias if county_bias_enabled else 1.0
        # Sub-unit-edge bias (Wasserman rule 5): like County-Edge Bias, on
        # edges that cross a sub-unit line, while the rule set is running.
        _rs = rule_set
        sub_bias = (float(getattr(_rs, "subunit_bias", 1.0))
                    if _rs is not None and _rs.key == RS.WASSERMAN
                    and self.subunit_array is not None else 1.0)
        sub_bias_array = self.subunit_array if sub_bias != 1.0 else None
        # Freeze the n=3 mix at run start. When n3_enabled is False, the dispatch
        # in the hot loop short-circuits BEFORE np.random.random() is even called,
        # so a pure n=2 run pays only a single bool check per iteration.
        n3_enabled = n3_probability > 0.0
        movable_edges = None
        if locked_districts:
            from mosaic.io.hot_start import HotStartError, validate_district_locks
            try:
                can_use_n3 = validate_district_locks(
                    hot_start_assignment, locked_districts, self.populations,
                    self.graph, num_districts, tolerance)
            except HotStartError as exc:
                self.state.update(status=AlgorithmStatus.ERROR, error_message=str(exc))
                return
            locked_nodes = np.isin(hot_start_assignment, locked_districts)
            movable_edges = ~(locked_nodes[ctx.edge_u] | locked_nodes[ctx.edge_v])
            n3_enabled = n3_enabled and can_use_n3
            log.info("Locked starting-plan districts: %s", [d + 1 for d in locked_districts])
        if n3_enabled:
            log.info(
                f"n=3 ReCom mix enabled: p={n3_probability:.1%}, "
                f"max_attempts_per_stage={n3_max_attempts_per_stage}"
            )
        # Flip dispatch short-circuits when disabled so the legacy ReCom-only
        # RNG sequence stays byte-identical at the cost of a single bool check.
        if flip_enabled:
            log.info(
                "Polish Flips enabled: two-piece logistic ramp "
                f"(5%->50% at p={flip_midpoint:.2f}->85%, steepness={_FLIP_STEEPNESS})"
            )

        # Neighborhood Severance: per-edge minority adjacency, precomputed per run.
        self.minority_cohesion_data = precompute_minority_cohesion_data(
            self.vap_data, ctx.edge_u, ctx.edge_v, ctx.real_edge_mask,
        )
        # Empty pool_weight means no group has any adjacency mass, and the score
        # then returns 0 (its best value) for every plan.
        self._set_race_applicable(
            "minority_cohesion",
            bool(self.minority_cohesion_data
                 and self.minority_cohesion_data.pool_weight),
        )
        if self.minority_cohesion_data is not None:
            _mc = self.minority_cohesion_data
            log.info(
                "Neighborhood Severance: total adjacency "
                + ", ".join(
                    f"{g}={_mc.total_adj.get(g, 0.0):.1f}"
                    for g in ("black", "latino", "asian")
                )
                + f"; N={_mc.n_precincts}"
            )

        # Community Dispersion: layered per-group minority cores, precomputed once
        # per run. Cores are k-independent (m is derived at score time), so this
        # survives a change in district count.
        self.community_congruence_data = precompute_community_congruence_data(
            self.vap_data, self.populations,
            ctx.edge_u, ctx.edge_v, ctx.real_edge_mask,
        )
        # No core above _MIN_CORE_POP means nothing to keep together, and the
        # score then returns 0 (its best value) for every plan.
        self._set_race_applicable(
            "community_congruence",
            bool(self.community_congruence_data
                 and self.community_congruence_data.n_cores),
        )
        if self.community_congruence_data is not None:
            _cc = self.community_congruence_data
            log.info(
                f"Community Dispersion: {_cc.n_cores} cores ("
                + ", ".join(f"T={T:.0%}:{n}"
                            for T, n in sorted(_cc.n_cores_by_layer.items(),
                                               reverse=True))
                + ")"
            )

        # ── Tolerance Ratchet setup ──────────────────────────────────────────
        # active_tolerance starts at the user's map-wide tolerance and only ever
        # tightens. effective_floor is clamped to the start so a preset already
        # at/below the floor stays flat (the ratchet becomes a no-op, never
        # loosens). When on, force pop-deviation components so pop_dev_max is
        # available regardless of the deviation score's weight.
        ratchet_mode = tolerance_ratchet_mode or "off"
        ratchet_ramp = (_RATCHET_RAMP_START, 1.0)
        ratchet_floor = min(_RATCHET_FLOOR, tolerance)
        staged = (rule_set is not None and rule_set.staged
                  and rule_set.tolerance < tolerance)
        if staged:
            # A staged start begins at the run's looser tolerance and has to
            # be at the rule set's own by `staged_reach` of the run. So the
            # ratchet runs whatever its setting, every iteration, with the
            # rule set's floor and window -- and its limit follows the
            # schedule rather than hugging the map (see `_apply_ratchet`).
            ratchet_mode = "staged"
            reach = min(1.0, max(0.05, float(rule_set.staged_reach)))
            ratchet_ramp = (min(_RATCHET_RAMP_START, 0.5 * reach), reach)
            ratchet_floor = rule_set.tolerance
        ratchet_on = ratchet_mode in ("standard", "strict", "staged")
        ratchet_strict = ratchet_mode in ("strict", "staged")
        _staged_logged = -1
        active_tolerance = tolerance
        if ratchet_on:
            # force_pop_components is set by _prepare_scoring, which reads the
            # ratchet mode itself, so a reweight cannot drop it.
            log.info(
                f"Tolerance Ratchet ({ratchet_mode}): {tolerance*100:.2f}% -> "
                f"{ratchet_floor*100:.2f}% over run progress "
                f"[{ratchet_ramp[0]:.0%}, {ratchet_ramp[1]:.0%}]"
                + (f" (staged start of {rule_set.title})" if staged else "")
            )
        self.state.update(active_pop_tolerance=active_tolerance)

        def _apply_ratchet() -> None:
            """Ratchet the hard tolerance down to hug the current map's max
            deviation, with the scheduled soft ceiling as the floor it can reach.

            target = max(soft_ceiling, map_max_dev): never below what the map
            achieves (no stranding) and never below the schedule (no
            over-tightening ahead of plan). Only ever decreases active_tolerance.
            """
            nonlocal active_tolerance, _staged_logged
            if staged:
                # The staged start's limit is its schedule. Hugging the map,
                # as the ordinary ratchet does, waits for the scores to pull
                # the deviation down, and at a tenth of a percent the
                # population score is far too faint to: the run would end
                # where it started. So new districts must meet the schedule,
                # and the ones drawn before it tightened are redrawn into it
                # as the run goes; moves only ever create districts inside
                # the limit.
                target = min(active_tolerance, ratchet_ceiling(
                    iteration / max_iterations, tolerance, ratchet_floor,
                    *ratchet_ramp))
                if target < active_tolerance:
                    active_tolerance = target
                    # Logged every 0.05 percentage points, not every step.
                    step = int(round(target * 2000.0))
                    if step != _staged_logged or target <= ratchet_floor:
                        if step != _staged_logged:
                            log.info(
                                "Staged start: tolerance %.3f%% at iteration "
                                "%d (max deviation %.3f%%)", target * 100,
                                iteration, current_ps.pop_dev_max)
                        _staged_logged = step
                    self.state.update(active_pop_tolerance=active_tolerance)
                return
            # current_ps.pop_dev_max is a percentage; convert to a fraction.
            target = ratchet_step(
                active_tolerance, iteration / max_iterations,
                tolerance, ratchet_floor, current_ps.pop_dev_max / 100.0,
                *ratchet_ramp,
            )
            if target < active_tolerance:
                active_tolerance = target
                self.state.update(active_pop_tolerance=active_tolerance)
                log.info(
                    f"Tolerance Ratchet: tightened to {target*100:.3f}% at iter "
                    f"{iteration} (max dev {current_ps.pop_dev_max:.3f}%)"
                )
                if rule is not None:
                    _rule_check_reach()

        worse_window: deque[int] = deque(maxlen=_ACCEPTANCE_WINDOW)
        # Opened once the first plan is scored (the term list comes from it);
        # named out here so the `finally` below can close it whichever way the
        # run ends.
        epoch_csv = None
        # The performance log (mosaic.perf): a no-op until the loop is about
        # to start, and whenever MOSAIC_PERF=0. `_perf_gauges` is what the
        # run can say about itself for a row; empty until there is a run.
        perf = PF.NULL
        _perf_gauges = dict

        try:
            # ── Initial partition ────────────────────────────────────────────
            log.info(
                f"Partitioning: {num_districts} districts, "
                f"{tolerance*100:.1f}% tolerance, {max_iterations} iters"
            )
            if hot_start_assignment is not None:
                self.state.update(
                    status=AlgorithmStatus.PARTITIONING,
                    status_message="Using starting plan...",
                )
                assignment = hot_start_assignment.astype(np.int32).copy()
                log.info(
                    f"Starting plan: skipping bipartition, using preloaded assignment "
                    f"({int(assignment.max()) + 1} districts, {len(assignment)} precincts)"
                )
            else:
                self.state.update(
                    status=AlgorithmStatus.PARTITIONING,
                    status_message="Creating initial partition...",
                )

                def _cancel_partition() -> bool:
                    return (self.state.check_should_stop()
                            or self.state.check_should_pause())

                assignment = None
                cancelled = False
                if (rule_set is not None and rule_set.compliant_start
                        and self.county_array is not None):
                    # Compliant start: each county's floor(P_c / I) whole
                    # districts are carved inside it first, then the rest of
                    # the map is built as usual (mosaic.recom.partition).
                    self.state.update(
                        status_message="Carving whole districts in counties...")
                    try:
                        built = create_compliant_partition(
                            self.graph, self.populations, num_districts,
                            tolerance, self.county_array, seed=seed,
                            on_progress=lambda c, t: self.state.update(
                                status_message=f"Compliant start: district {c}/{t}..."),
                            should_cancel=_cancel_partition,
                        )
                    except RuntimeError as exc:
                        log.warning("Compliant start failed (%s); building an "
                                    "ordinary starting plan instead.", exc)
                        built = False
                    if built is None:
                        cancelled = True
                    elif built:
                        assignment = built.assignment
                        names = self.county_names or []

                        def _cname(c: int) -> str:
                            return names[c] if c < len(names) else str(c)

                        self.state.update(carved_districts=tuple(built.carved),
                                          carve_skipped=tuple(built.skipped))
                        log.info(
                            "Compliant start: carved %d whole district(s) "
                            "inside %d county(ies)%s.",
                            len(built.carved), len({c for _d, c in built.carved}),
                            ("; could not carve " + ", ".join(
                                _cname(c) for c in built.skipped))
                            if built.skipped else "")
                if assignment is None and not cancelled:
                    assignment = create_initial_partition(
                        self.graph, self.populations, num_districts, tolerance,
                        seed=seed,
                        on_progress=lambda c, t: self.state.update(
                            status_message=f"Creating district {c}/{t}..."
                        ),
                        should_cancel=_cancel_partition,
                    )
                if assignment is None:
                    self.state.request_resume()
                    self.state.update(status=AlgorithmStatus.IDLE, status_message="")
                    return
                log.info("Initial partition complete")
            self.state.update(initial_assignment=assignment.copy(),
                              run_locked_districts=tuple(locked_districts))

            # ── Initial score ────────────────────────────────────────────────
            # Neighborhood Severance compares weighted cuts with an expectation
            # fixed by district and precinct counts. It has no starting-plan
            # baseline to initialize here.
            cut_edge_indices = ctx.compute_cut_edges(assignment)
            # Proposals exclude locked boundaries; scoring retains every cut edge.
            proposal_cut_indices = (cut_edge_indices if movable_edges is None
                                    else cut_edge_indices[movable_edges[cut_edge_indices]])
            # Everything the weights decide, built for this plan. Recreated for
            # every new run, and again on every reweight.
            _skw, compactness_cache = self._prepare_scoring(
                steer_config, assignment)
            current_ps = score_plan(cut_edge_indices, steer_config,
                                    assignment=assignment, **_skw)

            # ── Collinearity log ─────────────────────────────────────────
            # One observation per valid proposal, summarized per epoch: do the
            # scores the weights name move together, against each other, or
            # independently (see mosaic.collinearity). The terms are the ones
            # with a weight now. They change only on a manual reweight that
            # switches a score on or off, which rebuilds everything indexed
            # by them (see `_reweight`); between reweights the matrix and the
            # CSV's columns are one rectangle.
            _terms = tuple(term.key for term in plan_terms(current_ps,
                                                           base_config))
            _reads = readers(_terms)
            delta_log = CL.DeltaLog(_terms, epoch_length(max_iterations))
            _stamp = time.strftime("%Y%m%d_%H%M%S")
            epoch_csv = self._open_epoch_csv(_terms, _stamp)
            # The current plan's penalties, kept so a proposal costs one read
            # rather than two. Refreshed wherever current_ps is replaced.
            _current_pen = np.array(penalties(current_ps, steer_config, _reads),
                                    dtype=np.float64)
            # The starting plan's penalties: the one plan whose penalties the
            # user's weights were set against, and so what a re-anchor holds
            # each goal's level or influence relative to.
            _start_pen = dict(zip(_terms, _current_pen.tolist(), strict=True))
            _current_base = _base_total(current_ps)
            # The newest epoch's series values, handed to the history on every
            # tick so each reads as a step rather than a lone point.
            _epoch_values: dict[str, float] = {}
            # The user's own weights, by term: what a re-anchor measures its
            # band against. Replaced with base_config on a manual reweight.
            base = term_weights(base_config)
            log.info("Collinearity log: %d terms, epochs of %d iterations%s",
                     len(_terms), delta_log.epoch,
                     f" -> {epoch_csv.path}" if epoch_csv.path else "")

            self.state.update(
                status=AlgorithmStatus.RUNNING,
                status_message="Running ReCom...",
                current_assignment=assignment.copy(),
                current_score=_current_base,
                current_cut_edges=current_ps.cut_edges,
                best_assignment=assignment.copy(),
                best_score=_current_base,
                best_iteration=0,
                best_cut_edges=current_ps.cut_edges,
                best_temperature=0.0,
                score_breakdown=_build_score_breakdown(current_ps, base_config),
                best_score_breakdown=_build_score_breakdown(current_ps,
                                                            base_config),
            )

            # ── Rule set ─────────────────────────────────────────────────────
            # No rule set active -- the default -- `compliance` is None and
            # nothing below checks a plan or changes what the chain accepts.
            # With one, every accepted plan is checked against each of its
            # rules from scratch (mosaic.rules.compliance), and the best plan
            # that passes them all is kept apart from the best-scoring one:
            # the least total perimeter for Wasserman, the lowest score for
            # the House rule.
            compliance = tracker = None
            _ramp_span = 0
            _wass_share = 1.0
            _report = None

            def _offer_compliant(report) -> None:
                """Keep the current plan if it is the best compliant one."""
                if tracker.offer(assignment, report, _current_base):
                    self.state.update(
                        best_compliant_assignment=tracker.assignment,
                        best_compliant_iteration=tracker.iteration,
                        best_compliant_value=tracker.value,
                        best_compliant_report=report,
                        best_compliant_score=_current_base,
                        best_compliant_breakdown=_build_score_breakdown(
                            current_ps, base_config),
                        best_compliant_cut_edges=current_ps.cut_edges)

            def _compliance_finish() -> None:
                if compliance is None:
                    return
                if tracker.assignment is None:
                    log.info("Rule set %s: no plan passed every rule.",
                             rule_set.title)
                    return
                rep = tracker.report
                if tracker.criterion == "score":
                    what = f", score {tracker.value:.1f}"
                elif rep.perimeter_km is not None:
                    unit = ("km" if self.perimeter_data.units_to_km
                            else "map units")
                    what = f", total perimeter {rep.perimeter_km:,.1f} {unit}"
                else:
                    what = ""
                log.info("Rule set %s: best compliant plan at iteration %d%s.",
                         rule_set.title, tracker.iteration, what)

            if rule_set is not None:
                compliance = self.compliance_evaluator(rule_set, num_districts)
            if compliance is not None:
                tracker = RC.BestCompliantTracker(
                    "score" if rule_set.key == RULES_HOUSE else "perimeter")
                # The ramp only means something with the Wasserman score on.
                if (steer_config.weight_wasserman_splits > 0
                        or steer_config.weight_wasserman_shortfall > 0
                        or steer_config.weight_wasserman_subunits > 0):
                    _ramp_span = rule_set.ramp_iterations(max_iterations)
                _report = compliance.evaluate(assignment, 0)
                self.state.update(compliance=_report)
                _offer_compliant(_report)
                log.info(
                    "Rule set %s: %s at the start.%s", rule_set.title,
                    "every rule passes" if _report.all_pass else
                    "failing " + ", ".join(c.label for c in _report.checks
                                           if not c.passed),
                    (f" Wasserman weights ramp from "
                     f"{rule_set.ramp_start_share:.0%} to full by iteration "
                     f"{_ramp_span}." if _ramp_span else ""))

            def _wass_part(ps) -> float:
                """The Wasserman score's share of a plan's steering total."""
                return (steer_config.weight_wasserman_splits
                        * ps.wasserman_splits_score
                        + steer_config.weight_wasserman_shortfall
                        * ps.wasserman_shortfall_score
                        + steer_config.weight_wasserman_subunits
                        * ps.wasserman_subunit_score)

            # A staged start's stragglers: districts drawn before the limit
            # tightened and still outside it. Moves only ever create districts
            # inside the limit, but nothing makes the chain redraw one that
            # is already outside, and the population score is far too faint
            # at a tenth of a percent to. So at acceptance each straggler
            # costs what one county rule violation costs (the temperature,
            # without the Wasserman score), and a move that redraws one wins
            # the way a move that mends a split does.
            _pops_f = self.populations.astype(np.float64)

            def _stragglers(asg) -> int:
                if not staged:
                    return 0
                dp = np.bincount(asg, weights=_pops_f, minlength=num_districts)
                return int(np.count_nonzero(
                    np.abs(dp - ideal_pop) > active_tolerance * ideal_pop + 1e-6))

            def _straggler_weight() -> float:
                w = 10.0 * max(steer_config.weight_wasserman_splits,
                               steer_config.weight_wasserman_shortfall)
                if w > 0.0:
                    return w * _wass_share
                return ann.temperature if ann is not None else 0.0

            # ── Annealing init ───────────────────────────────────────────────
            if annealing_config.enabled:
                ann = init_annealing(current_ps.total, annealing_config, max_iterations)
                log.info(
                    f"Annealing ({annealing_config.cooling_mode}): "
                    f"initial_temp={ann.initial_temp:.3f}, "
                    f"cooling_rate={ann.cooling_rate:.6f}"
                )
                self.state.update(current_temperature=ann.temperature)
            else:
                ann = None
                log.info("Annealing disabled")

            # ── Texas House county rule ──────────────────────────────────────
            # Off -- the default -- `rule` is None and every use of it below
            # is behind that one check, so the run draws the same random
            # numbers and compares the same floats it always has.
            rule = tally = None
            _best_V = None
            _rule_shown = None
            _repair_ctx = _repair_rate = _repairs = None
            _repair_p = 0.0
            if rule_config is not None and rule_config.enabled:
                if self.county_array is None:
                    log.warning("Texas House county rule needs a County "
                                "column; running without it.")
                else:
                    # Classified at the rule's legal variation, fixed for the
                    # run; the run's tolerance (and the Tolerance Ratchet)
                    # only governs moves.
                    _legal = float(rule_config.legal_variation)
                    tally = CR.RuleTally(self.county_array, self.populations,
                                         num_districts, ideal_pop,
                                         _legal, assignment)
                    _best_V = tally.V
                    rule = CR.RuleSchedule(
                        rule_config, max_iterations,
                        start_locked=(hot_start_assignment is not None
                                      and tally.V == 0))
                    _counts = np.bincount(tally.kind, minlength=3)
                    log.info(
                        "County rule: %d exact-fit, %d small and %d surplus "
                        "counties at +/-%.2f%% legal variation (run "
                        "tolerance %.2f%%).",
                        _counts[CR.EXACT], _counts[CR.SMALL],
                        _counts[CR.SURPLUS], _legal * 100,
                        active_tolerance * 100)
                    self.state.update(rule_ramp_iter=rule.ramp_iter,
                                      rule_lock_iter=rule.lock_iter,
                                      rule_legal=_legal)
                    # Repair moves (mosaic.recom.repair): per-county caches,
                    # the proposal rate and the recent-repairs window.
                    _repair_ctx = RP.RepairContext(ctx, self.county_array,
                                                   self.populations)
                    _repair_rate = RP.RepairRate(rule_config.repair_rate)
                    _repairs = RP.RepairLog()
                    log.info("County rule repairs: rate %.3f at Lock, from "
                             "%.3f at Ramp start.", _repair_rate.rate_lock,
                             min(RP.RATE_RAMP_START, _repair_rate.rate_lock))
                    if rule.start_locked:
                        log.info("County rule: the starting plan has no "
                                 "violations, so the run begins in Lock.")
                    else:
                        log.info(
                            "County rule: V=%d at the start; Free until "
                            "iteration %d, Ramp until %d, then Lock. Weight "
                            "%s, x%.0f by Lock.",
                            tally.V, rule.ramp_iter, rule.lock_iter,
                            ("automatic" if rule.auto_weight
                             else f"{rule.weight_start:g}"),
                            rule.weight_factor)

            def _publish_rule() -> None:
                """Put the rule's readout on the state when it has changed."""
                nonlocal _rule_shown
                repairs = _repairs.counts(self.state.current_iteration)
                shown = (rule.phase, tally.V, rule.cap, rule.rejects, repairs)
                if shown != _rule_shown:
                    _rule_shown = shown
                    self.state.update(rule_phase=rule.phase, rule_V=tally.V,
                                      rule_cap=rule.cap, rule_limit=rule.limit,
                                      rule_rejects=rule.rejects,
                                      rule_repairs=repairs)

            _rule_unreached: set = set()

            def _rule_check_reach() -> None:
                """Warn about exact fit counties the run's tolerance cannot
                divide into any N in F: at the start, and again for any a
                Tolerance Ratchet step adds. The classes do not change."""
                items = CR.unreachable(tally.county_pops, ideal_pop,
                                       tally.legal, active_tolerance)
                new = [it for it in items if it[0] not in _rule_unreached]
                if not new:
                    return
                _rule_unreached.update(c for c, _r, _f in new)
                self.state.update(rule_unreachable=tuple(sorted(
                    _rule_unreached)))
                log.warning("County rule at %.3f%% run tolerance: %s",
                            active_tolerance * 100,
                            CR.unreachable_text(new, self.county_names))

            if rule is not None:
                _rule_check_reach()

            def _rule_phase_end(phase: str, at: int) -> None:
                """Note V as ``phase`` ends, for the run's report."""
                with self.state._lock:
                    self.state.rule_report = {
                        **self.state.rule_report,
                        phase: {"V": tally.V, "iteration": at}}
                log.info("County rule: V=%d at the end of %s (iteration %d)",
                         tally.V, CR.PHASE_LABELS[phase], at)

            def _rule_finish() -> None:
                _compliance_finish()
                if rule is None:
                    return
                _rule_phase_end(rule.phase, iteration)
                _publish_rule()
                log.info("County rule: %d proposals refused, %d stalls",
                         rule.rejects, rule.stalls)

            def _rule_rank_best() -> None:
                """From Ramp on the best plan is the one with the fewest
                violations, then the lowest score. The plan that was best on
                score alone gives way at once to a current plan that has
                fewer."""
                nonlocal _best_V
                if (tally.V, _current_base) < (_best_V, self.state.best_score):
                    _best_V = tally.V
                    self.state.update(
                        best_assignment=assignment.copy(),
                        best_score=_current_base,
                        best_iteration=iteration,
                        best_cut_edges=current_ps.cut_edges,
                        best_temperature=ann.temperature if ann else 0.0,
                        best_score_breakdown=_build_score_breakdown(
                            current_ps, base_config))
                self.state.update(best_rule_V=_best_V)

            if rule is not None:
                rule.begin(0, tally.V, ann.temperature if ann is not None else None)
                if rule.ranked:
                    self.state.update(best_rule_V=_best_V)
                _publish_rule()

            # ── History ──────────────────────────────────────────────────────
            # Bounded and decimating: which series are kept depends on which
            # scores are on, and the first point is the starting plan.
            with self.state._lock:
                self.state.history.begin_run(base_config)
                self.state.history.tick(
                    0, current_ps, ann.temperature if ann is not None else None,
                    extra={SCORE: _current_base})

            # ── Main loop ────────────────────────────────────────────────────
            self.state.update(start_time=time.time())
            log.info(f"Starting ReCom loop: {max_iterations} iterations")

            _last_map_time = 0.0
            _launch_watch_fired = False
            # When re-anchoring may act. Launch Watch is the run's own marker
            # for "the opening is over", so adaptation starts after it has
            # fired; with no Launch Watch to wait for -- annealing off, or the
            # option off -- the same iteration serves, so the setting is never
            # silently inert. It stops at the guide point, where Guided
            # cooling reaches its target temperature.
            _reanchor_from = annealing_config.launch_watch_iter
            _reanchor_until = int(annealing_config.guide_fraction
                                  * max_iterations)

            def _accept_rate():
                """Share of recent worse moves accepted; None until there are
                enough to mean something. Only asked for at recorded points."""
                if len(worse_window) < 10:
                    return None
                return sum(worse_window) / len(worse_window)

            def _close_epoch():
                """End the epoch at this iteration and start a new one.

                Returns the epoch's report, or None when nothing was
                observed.

                Writes the row, publishes the series, and leaves the log
                empty. Called at every epoch boundary, and early on a manual
                reweight: the weights the covariance was gathered under have
                just stopped being the weights, so an epoch that straddled
                the change would describe neither objective.
                """
                nonlocal _epoch_values
                report = delta_log.close(iteration, _steer_weights())
                if report is None:
                    return None
                epoch_csv.write(report)
                values = {EFFECTIVE_OBJECTIVES: report.all.effective}
                for term, share in report.all.influence.items():
                    values[influence_series(term)] = share
                for term, weight in report.weights.items():
                    values[steer_weight_series(term)] = weight
                _epoch_values = values
                with self.state._lock:
                    self.state.collinearity = report
                return report

            def _reanchor_now(report) -> None:
                """Nudge the steering weights from the epoch just closed.

                A light path on purpose, not a reweight: only the weights
                change, and nothing a score needs computing depends on how
                much the total charges for it. So ``_prepare_scoring`` is not
                rebuilt, the history is not reconfigured, the reweight count
                does not move and the run stays replayable from its seed --
                the schedule is part of the run, the way the Tolerance
                Ratchet is, not an edit to it.

                The current plan is not re-scored either. Its penalties did
                not change, and the rescale inside ``reanchor`` chose the one
                common factor that leaves this plan's steering total where it
                was, so the total is corrected arithmetically from the
                penalties already in hand and the temperature keeps its
                meaning.
                """
                nonlocal steer_config, current_ps
                result = RA.reanchor(
                    reanchor_mode, base, _steer_weights(), _start_pen, report,
                    gamma=reanchor_gamma, clamp=reanchor_clamp,
                    damping=reanchor_damping)
                if result is None:
                    return
                steer_config = with_weights(base_config, result.weights)
                w = np.array([result.weights[t] for t in _terms],
                             dtype=np.float64)
                current_ps = replace(current_ps,
                                     total=float(_current_pen @ w))
                _bound = [t for t, r in result.relative.items()
                          if r >= reanchor_clamp - 1e-9
                          or r <= 1.0 / reanchor_clamp + 1e-9]
                log.info(
                    "Re-anchored at iteration %d (%s): %s%s%s",
                    iteration, reanchor_mode,
                    ", ".join(f"{t} x{result.relative[t]:.2f}"
                              for t in _terms if t in result.relative),
                    f"; all x{result.scale:.3f} to hold the total"
                    if abs(result.scale - 1.0) > 1e-9 else "",
                    f"; at the limit: {', '.join(_bound)}" if _bound else "")

            def _steer_weights() -> dict:
                """The weights the chain is accepting proposals on."""
                return {term.key: term.weight
                        for term in plan_terms(current_ps, steer_config)}

            def _reweight(new_config) -> None:
                """Switch the running chain to ``new_config``.

                A weight change is a change of objective, so nothing the chain
                carries from the old one can be read as it stands: the current
                plan's total, the best plan's total, and the temperature are
                all in the old units. Each is rebased here rather than left to
                drift, which is what makes the change usable mid-run instead of
                merely applied.
                """
                nonlocal base_config, steer_config, _skw, compactness_cache
                nonlocal current_ps, _current_pen, _current_base, _start_pen
                nonlocal base, _epoch_values, _best_V
                nonlocal _terms, _reads, delta_log, epoch_csv
                old_total = current_ps.total

                # 0. The epoch so far was gathered under the old weights; it
                #    is closed here rather than allowed to straddle the change.
                _close_epoch()

                # 1. Everything the weights decide, for the plan on screen.
                _skw, compactness_cache = self._prepare_scoring(
                    new_config, assignment, perimeter_ref=self._perimeter_ref)
                # 2. The current plan, in the new units. A manual edit
                #    replaces the user's weights, so re-anchoring starts over
                #    from them and from this plan: it is the newest moment at
                #    which what was set and what it buys agree.
                base_config = steer_config = new_config
                current_ps = score_plan(cut_edge_indices, new_config,
                                        assignment=assignment, **_skw)
                breakdown = _build_score_breakdown(current_ps, new_config)
                # The run's terms are the scores with a weight *now*. A score
                # switched off (or folded into Compactness) leaves the list,
                # and one switched on joins it: everything below that is
                # indexed by term -- the penalty vector, the starting
                # penalties, the epoch log, a re-anchor's weights -- is
                # rebuilt on the new list, so none of them can name a score
                # the configuration no longer has or miss one it gained.
                _new_terms = tuple(term.key for term in plan_terms(
                    current_ps, new_config))
                if _new_terms != _terms:
                    log.info("Scores in play changed at iteration %d: %s",
                             iteration,
                             "; ".join(filter(None, (
                                 "off: " + ", ".join(
                                     t for t in _terms if t not in _new_terms)
                                 if set(_terms) - set(_new_terms) else "",
                                 "on: " + ", ".join(
                                     t for t in _new_terms if t not in _terms)
                                 if set(_new_terms) - set(_terms) else ""))))
                    _terms = _new_terms
                    _reads = readers(_terms)
                    _epoch = delta_log.epoch
                    delta_log = CL.DeltaLog(_terms, _epoch)
                    delta_log.start = iteration
                    # The epoch file is a rectangle with one term list for a
                    # header, so a new list starts a new file beside it.
                    epoch_csv.close()
                    epoch_csv = self._open_epoch_csv(
                        _terms,
                        f"{_stamp}_r{self.state.reweight_count + 1}")
                    if epoch_csv.path:
                        log.info("Collinearity log continues in %s",
                                 epoch_csv.path)
                _current_pen = np.array(
                    penalties(current_ps, new_config, _reads),
                    dtype=np.float64)
                _current_base = current_ps.total
                _start_pen = dict(zip(_terms, _current_pen.tolist(),
                                      strict=True))
                base = term_weights(new_config)

                # 3. The best plan, in the new units too. The two totals are
                #    only comparable once both have been re-scored, and the
                #    plan that was best under the old weights need not be best
                #    under these.
                with self.state._lock:
                    best_assignment = (self.state.best_assignment.copy()
                                       if self.state.best_assignment is not None
                                       else None)
                    best_iteration = self.state.best_iteration
                best_total = float("inf")
                best_breakdown: dict = {}
                best_cuts = 0
                if best_assignment is not None:
                    best_cut_indices = ctx.compute_cut_edges(best_assignment)
                    best_skw, _best_cache = self._prepare_scoring(
                        new_config, best_assignment,
                        perimeter_ref=self._perimeter_ref)
                    best_ps = score_plan(best_cut_indices, new_config,
                                         assignment=best_assignment, **best_skw)
                    best_total = best_ps.total
                    best_breakdown = _build_score_breakdown(best_ps, new_config)
                    best_cuts = best_ps.cut_edges
                if rule is not None and best_assignment is not None:
                    _best_V = CR.count_violations(
                        best_assignment, self.county_array, self.populations,
                        num_districts, ideal_pop, tally.legal)
                if (current_ps.total < best_total
                        if rule is None or not rule.ranked else
                        (tally.V, current_ps.total) < (_best_V, best_total)):
                    if rule is not None:
                        _best_V = tally.V
                    best_assignment = assignment.copy()
                    best_total = current_ps.total
                    best_iteration = iteration
                    best_breakdown = breakdown
                    best_cuts = current_ps.cut_edges

                # 3b. The best compliant plan too: its score was in the old
                #     units. Ranked by score (the House rule set), its rank
                #     moves with it; ranked by perimeter it does not.
                if tracker is not None and tracker.assignment is not None:
                    _bc = tracker.assignment
                    _bc_skw, _bc_cache = self._prepare_scoring(
                        new_config, _bc, perimeter_ref=self._perimeter_ref)
                    _bc_ps = score_plan(ctx.compute_cut_edges(_bc), new_config,
                                        assignment=_bc, **_bc_skw)
                    tracker.rescore(_bc_ps.total)
                    self.state.update(
                        best_compliant_value=tracker.value,
                        best_compliant_score=_bc_ps.total,
                        best_compliant_breakdown=_build_score_breakdown(
                            _bc_ps, new_config),
                        best_compliant_cut_edges=_bc_ps.cut_edges)

                # 4. Temperature is a scale on score differences, so it only
                #    means the same thing after being scaled the way the scores
                #    were. The cooling rate is a per-iteration ratio and is
                #    left alone.
                if ann is not None and old_total > 0.0 and current_ps.total > 0.0:
                    factor = current_ps.total / old_total
                    ann.temperature *= factor
                    ann.initial_temp *= factor
                    if rule is not None:
                        rule.rescale(factor)

                # 5. The new config takes over for the rest of the loop, and
                #    the acceptance window starts again: the moves in it were
                #    judged against the old objective.
                worse_window.clear()
                # The epoch just closed was the old objective's, so its
                # summaries describe nothing that is still true. The steering
                # weights are the only ones that carry over, and they are now
                # the edited ones until the next epoch says otherwise.
                _epoch_values = {steer_weight_series(t): w
                                 for t, w in base.items()}
                with self.state._lock:
                    self.state.score_config = new_config
                    self.state.reweight_count += 1
                    count = self.state.reweight_count
                    # 6. The charts need to know: series that were not being
                    #    kept start being kept from here, and the iteration is
                    #    marked so a reader can see the objective changed.
                    self.state.history.reconfigure(new_config, iteration)
                self.state.update(
                    current_score=current_ps.total,
                    current_cut_edges=current_ps.cut_edges,
                    score_breakdown=breakdown,
                    best_assignment=best_assignment,
                    best_score=best_total,
                    best_iteration=best_iteration,
                    best_cut_edges=best_cuts,
                    best_score_breakdown=best_breakdown,
                    best_rule_V=(_best_V if rule is not None and rule.ranked
                                 else None),
                    current_temperature=(ann.temperature if ann is not None
                                         else 0.0),
                    map_needs_update=True,
                    status_message=f"Weights updated at iteration {iteration}",
                )
                log.info(
                    "Reweighted at iteration %d (%d so far): score %.1f -> %.1f, "
                    "best %.1f at iteration %d%s. A reweighted run is no longer "
                    "replayable from its seed.",
                    iteration, count, old_total, current_ps.total, best_total,
                    best_iteration,
                    (f", temperature x{current_ps.total / old_total:.3f}"
                     if ann is not None and old_total > 0.0
                     and current_ps.total > 0.0 else ""),
                )

            # Named before the loop so the closures above (the ratchet, the
            # epoch) hold even for a run of no iterations at all.
            iteration = 0
            _flip_p = 0.0

            # ── Performance log ──────────────────────────────────────────
            # Timing and counting only: nothing below that mentions `perf`
            # draws a random number, reads one, or decides anything. Opened
            # last so the first window is the loop and nothing before it.
            def _perf_gauges() -> dict:
                return dict(
                    iteration=iteration,
                    temperature=ann.temperature if ann is not None else None,
                    active_tolerance=active_tolerance,
                    flip_p=_flip_p,
                    score=_current_base,
                    best_score=self.state.best_score,
                    accept_rate=_accept_rate(),
                    cut_edges=current_ps.cut_edges,
                    history=self.state.history,
                    rule_phase=rule.phase if rule is not None else None,
                    rule_V=tally.V if rule is not None else None,
                    rule_cap=rule.cap if rule is not None else None,
                    rule_rejects=rule.rejects if rule is not None else None,
                )

            perf = PF.open_perf_log(
                output_dir() / "run_logs", _stamp,
                self._perf_meta(
                    base_config, annealing_config,
                    districts=num_districts, pop_tolerance=tolerance,
                    tolerance_ratchet_mode=ratchet_mode,
                    max_iterations=max_iterations, seed=seed,
                    tree_mode=tree_mode,
                    county_bias_enabled=county_bias_enabled,
                    county_bias=effective_bias,
                    subunit_bias=sub_bias,
                    flip_enabled=flip_enabled, flip_midpoint=flip_midpoint,
                    flip_steepness=_FLIP_STEEPNESS,
                    n3_enabled=n3_enabled, n3_probability=n3_probability,
                    n3_max_attempts_per_stage=n3_max_attempts_per_stage,
                    reanchor_mode=reanchor_mode,
                    county_rule=(dict(vars(rule_config)) if rule is not None
                                 else None),
                    rule_set=(None if rule_set is None else {
                        "key": rule_set.key, "tolerance": rule_set.tolerance,
                        "staged": rule_set.staged, "ramp": rule_set.ramp,
                        "compliant_start": rule_set.compliant_start}),
                    locked_districts=len(locked_districts),
                    hot_start=hot_start_assignment is not None,
                    epoch_length=delta_log.epoch,
                ))
            if perf.enabled:
                log.info("Performance log: %s", perf.path)
            for iteration in range(1, max_iterations + 1):
                # Checked at the top, not the bottom: an invalid proposal
                # skips the rest of the iteration, and a run whose proposals
                # are all failing is the one that most needs its rows.
                if perf.due():
                    perf.row(**_perf_gauges())
                # Launch Watch: re-anchor temperature after the first N iters
                # using the post-warmup current score rather than the initial.
                if (
                    ann is not None
                    and annealing_config.launch_watch
                    and not _launch_watch_fired
                    and iteration > annealing_config.launch_watch_iter
                ):
                    remaining = max_iterations - iteration + 1
                    relaunch_temperature(
                        ann, current_ps.total, annealing_config, remaining,
                    )
                    _launch_watch_fired = True
                    log.info(
                        f"Launch Watch (iter {iteration}): re-anchored temp "
                        f"to {ann.initial_temp:.3f}, "
                        f"cooling_rate={ann.cooling_rate:.6f}"
                    )
                # Stop, pause and a pending reweight are asked for together:
                # one lock acquisition at the top of the iteration.
                _stop, _pause, _new_config = self.state.take_control()
                if _new_config is not None:
                    _reweight(_new_config)
                if _stop:
                    log.info("Stopped by user")
                    _close_epoch()
                    _rule_finish()
                    self.state.update(
                        status=AlgorithmStatus.IDLE,
                        status_message="Stopped",
                        end_time=time.time(),
                        map_needs_update=True,
                    )
                    return

                if _pause:
                    # The window ends here, so paused time is in no row.
                    perf.row(**_perf_gauges())
                    _pause_start = time.time()
                    self.state.update(
                        status=AlgorithmStatus.PAUSED,
                        status_message="Paused",
                        pause_time=_pause_start,
                    )
                    while True:
                        # A reweight made while paused takes effect here, so
                        # the map and the score tiles show the new weights
                        # before Resume rather than after the next iteration.
                        _stop, _pause, _new_config = self.state.take_control()
                        if _new_config is not None:
                            _reweight(_new_config)
                            self.state.update(status=AlgorithmStatus.PAUSED)
                        if _stop:
                            _close_epoch()
                            _rule_finish()
                            self.state.update(
                                status=AlgorithmStatus.IDLE,
                                status_message="Stopped",
                                end_time=time.time(),
                                pause_time=0.0,
                            )
                            perf.resume()       # the pause is not run time
                            return
                        if not _pause:
                            break
                        time.sleep(0.05)
                    # Shift start_time forward by pause duration so IPS stays accurate
                    (current_start,) = self.state.get("start_time")
                    self.state.update(
                        start_time=current_start + (time.time() - _pause_start),
                        pause_time=0.0,
                        status=AlgorithmStatus.RUNNING,
                        status_message="Running ReCom...",
                    )
                    perf.resume()

                if _ramp_span:
                    _wass_share = (rule_set.ramp_share(iteration, max_iterations)
                                   if iteration < _ramp_span else 1.0)
                if rule is not None:
                    _left = rule.begin(
                        iteration, tally.V,
                        ann.temperature if ann is not None else None)
                    if _left is not None:
                        _rule_phase_end(_left, iteration - 1)
                        if _left == CR.FREE:
                            _rule_rank_best()
                        _publish_rule()

                # ── Proposal dispatch ────────────────────────────────────────
                # Order: flip wins over n=3, which wins over n=2. Each branch
                # short-circuits when its enable flag is False so a pure
                # n=2 ReCom run pays only a single bool check per iteration.
                if flip_enabled:
                    _progress = iteration / max_iterations if max_iterations > 0 else 0.0
                    _flip_p = flip_rate_curve(_progress, flip_midpoint, _FLIP_STEEPNESS)
                else:
                    _flip_p = 0.0
                # A repair move (mosaic.recom.repair) comes first: only with
                # the rule on and V > 0, at the phase's rate. With the rule
                # off or V = 0 this draws nothing, so such a run is the run it
                # always was.
                _repair_p = 0.0
                if rule is not None and tally.V > 0:
                    _repair_p = _repair_rate.probability(
                        rule.phase, iteration, rule.ramp_iter, rule.lock_iter)
                if _repair_p > 0.0 and np.random.random() < _repair_p:
                    _move, _move_i = "repair", PF.REPAIR
                    perf.lap(PF.CONTROL)
                    _t0 = time.perf_counter()
                    _repaired = RP.propose_repair(
                        _repair_ctx, assignment, tally, ideal_pop,
                        active_tolerance, locked=locked_districts)
                    _slow = _repair_rate.observe(
                        (time.perf_counter() - _t0) * 1000.0)
                    if _slow:
                        log.info(_slow)
                    valid = _repaired is not None
                    _repairs.tried_at(iteration, valid)
                    if valid:
                        new_assignment = _repaired
                        new_cut_indices = ctx.compute_cut_edges(new_assignment)
                    else:
                        new_assignment, new_cut_indices = assignment, cut_edge_indices
                elif flip_enabled and np.random.random() < _flip_p:
                    _move, _move_i = "flip", PF.FLIP
                    perf.lap(PF.CONTROL)
                    new_assignment, valid, new_cut_indices = flip_step_ig(
                        ctx, assignment, self.populations, ideal_pop, active_tolerance,
                        proposal_cut_indices,
                        county_array=self.county_array,
                        county_bias=effective_bias,
                        subunit_array=sub_bias_array, subunit_bias=sub_bias,
                        _stats=perf.flip_stats,
                    )
                elif n3_enabled and np.random.random() < n3_probability:
                    _move, _move_i = "recom3", PF.RECOM3
                    perf.lap(PF.CONTROL)
                    new_assignment, valid, new_cut_indices = recom_step_ig_n3(
                        ctx, assignment, self.populations, ideal_pop, active_tolerance,
                        proposal_cut_indices,
                        county_array=self.county_array, county_bias=effective_bias,
                        subunit_array=sub_bias_array, subunit_bias=sub_bias,
                        max_attempts_per_stage=n3_max_attempts_per_stage,
                        _stats=perf.n3_stats,
                    )
                else:
                    _move, _move_i = "recom2", PF.RECOM2
                    perf.lap(PF.CONTROL)
                    new_assignment, valid, new_cut_indices = recom_step_ig(
                        ctx, assignment, self.populations, ideal_pop, active_tolerance,
                        proposal_cut_indices,
                        county_array=self.county_array, county_bias=effective_bias,
                        subunit_array=sub_bias_array, subunit_bias=sub_bias,
                    )
                perf.proposed(_move_i, valid)

                if not valid:
                    self.state.update(current_iteration=iteration,
                                      current_flip_rate=_flip_p)
                    if ann is not None:
                        cool_temperature(ann)
                    perf.lap(PF.STATE_UPDATE)
                    continue

                # ── County rule ──────────────────────────────────────────────
                # The proposal's violation count, and the ratchet: a refused
                # proposal is dropped here, before it is scored, the way an
                # invalid one is.
                if rule is not None:
                    perf.lap(PF.CONTROL)
                    _v_cur = tally.V
                    _v_prop = tally.move(assignment, new_assignment)
                    if not rule.allows(_v_prop, _v_cur):
                        tally.move(new_assignment, assignment)
                        if rule.refused(iteration):
                            if rule.phase == CR.RAMP:
                                log.info(
                                    "County rule: %d proposals refused in a "
                                    "row at iteration %d (V=%d, cap=%d); "
                                    "allowing one more violation for the "
                                    "next %d iterations.",
                                    CR.STALL_REJECTS, iteration, _v_cur,
                                    rule.cap, CR.STALL_RELIEF_ITERATIONS)
                            elif rule.stalls == 1 or rule.stalls % 100 == 0:
                                log.info(
                                    "County rule: %d proposals refused in a "
                                    "row in Lock at iteration %d (V=%d). "
                                    "Lock is not relaxed.",
                                    CR.STALL_REJECTS, iteration, _v_cur)
                        perf.lap(PF.COUNTY_RULE)
                        self.state.update(current_iteration=iteration,
                                          current_flip_rate=_flip_p)
                        _publish_rule()
                        if ann is not None:
                            cool_temperature(ann)
                        perf.lap(PF.STATE_UPDATE)
                        continue
                    rule.passed()
                    perf.lap(PF.COUNTY_RULE)

                # ── Score proposal ───────────────────────────────────────────
                if compactness_cache is not None:
                    compactness_cache.propose(new_assignment, _skw)
                    perf.lap(PF.CACHE_PROPOSE)
                proposed_ps = score_plan(new_cut_indices, steer_config,
                                         assignment=new_assignment, **_skw)
                perf.scored()

                # ── Metropolis acceptance ────────────────────────────────────
                # With the county rule on, each side carries its violations at
                # this iteration's weight. The plan's own score never does:
                # the weight moves during the run, so a total that included
                # it could not be compared from one phase to the next.
                if ann is not None:
                    _e_cur, _e_prop = current_ps.total, proposed_ps.total
                    if rule is not None:
                        _e_cur += rule.weight * _v_cur
                        _e_prop += rule.weight * _v_prop
                    if _wass_share < 1.0:
                        # The Wasserman rule set's ramp, the House rule's way
                        # of applying a rule delicately: early on the chain
                        # weighs the county rule at a share of its weight, so
                        # the search is not frozen before it has moved. The
                        # plan's own score keeps the full weight.
                        _e_cur -= (1.0 - _wass_share) * _wass_part(current_ps)
                        _e_prop -= (1.0 - _wass_share) * _wass_part(proposed_ps)
                    if staged and active_tolerance < tolerance:
                        _sw = _straggler_weight()
                        _e_cur += _sw * _stragglers(assignment)
                        _e_prop += _sw * _stragglers(new_assignment)
                    is_worse = _e_prop > _e_cur
                    accepted = accept_proposal(_e_cur, _e_prop, ann)
                    cool_temperature(ann)
                    if is_worse:
                        worse_window.append(1 if accepted else 0)
                else:
                    accepted = True
                    is_worse = False
                perf.lap(PF.ACCEPT)

                # ── Collinearity ─────────────────────────────────────────
                # One observation per valid proposal: what the proposal would
                # do to every penalty, whether it was taken, and what made it.
                _proposed_pen = np.array(
                    penalties(proposed_ps, steer_config, _reads),
                    dtype=np.float64)
                delta_log.observe(_proposed_pen - _current_pen, accepted,
                                  _move, level=_proposed_pen)
                perf.lap(PF.COLLINEARITY)

                if accepted:
                    if compactness_cache is not None:
                        compactness_cache.accept()
                    assignment = new_assignment
                    cut_edge_indices = new_cut_indices
                    proposal_cut_indices = (cut_edge_indices if movable_edges is None
                                            else cut_edge_indices[movable_edges[cut_edge_indices]])
                    current_ps = proposed_ps
                    _current_pen = _proposed_pen
                    _current_base = _base_total(current_ps)
                    if rule is not None:
                        rule.took(_v_prop)
                        if _move_i == PF.REPAIR:
                            _repairs.accepted_at()
                            perf.repaired(_v_cur - _v_prop)
                    # Built before the update rather than inside its argument
                    # list, so the plan copy and the breakdown are timed as
                    # taking the plan and the update as the update.
                    _shown = assignment.copy()
                    _breakdown = _build_score_breakdown(current_ps, base_config)
                    _rules = {}
                    if compliance is not None:
                        _report = compliance.evaluate(assignment, iteration)
                        _offer_compliant(_report)
                        _rules = {"compliance": _report}
                    perf.accepted(_move_i)
                    perf.lap(PF.APPLY)
                    self.state.update(
                        current_iteration=iteration,
                        current_flip_rate=_flip_p,
                        current_assignment=_shown,
                        current_score=_current_base,
                        current_cut_edges=current_ps.cut_edges,
                        successful_steps=self.state.successful_steps + 1,
                        score_breakdown=_breakdown,
                        **_rules,
                    )
                else:
                    if rule is not None:
                        tally.move(new_assignment, assignment)
                    self.state.update(current_iteration=iteration,
                                      current_flip_rate=_flip_p)
                if rule is not None:
                    _publish_rule()
                perf.lap(PF.STATE_UPDATE)

                with self.state._lock:
                    # The display interval is live-editable. Read it under the
                    # existing lock, rather than retaining the run-start value.
                    map_render_interval = self.state.map_render_interval

                    # One point per `stride` iterations (see mosaic.history);
                    # in between this only notes the newest iteration.
                    self.state.history.tick(
                        iteration, current_ps,
                        ann.temperature if ann is not None else None,
                        _accept_rate,
                        extra=({**_epoch_values, SCORE: _current_base}
                               if rule is None else
                               {**_epoch_values, SCORE: _current_base,
                                RULE_V: tally.V,
                                RULE_LIMIT: (float("nan") if rule.limit is None
                                             else rule.limit)}))
                    if ann is not None:
                        self.state.current_temperature = ann.temperature
                        self.state.accepted_worse = ann.accepted_worse
                        self.state.rejected_worse = ann.rejected_worse
                perf.lap(PF.HISTORY)

                # ── Best plan tracking
                # ... on the user's own weights, whatever the chain is being
                # steered with: a plan is better because it is better by what
                # the person asked for, not by what the schedule is nudging.
                # From the county rule's Ramp on, fewest violations first.
                if accepted and (
                        _current_base < self.state.best_score
                        if rule is None or not rule.ranked else
                        (tally.V, _current_base)
                        < (_best_V, self.state.best_score)):
                    if rule is not None:
                        _best_V = tally.V
                        if rule.ranked:
                            self.state.update(best_rule_V=_best_V)
                    self.state.update(
                        best_assignment=assignment.copy(),
                        best_score=_current_base,
                        best_iteration=iteration,
                        best_cut_edges=current_ps.cut_edges,
                        best_temperature=ann.temperature if ann else 0.0,
                        best_score_breakdown=_build_score_breakdown(
                            current_ps, base_config),
                    )
                    perf.lap(PF.BEST)
                    # Standard ratchet: only new-best plans are eligible.
                    if ratchet_on and not ratchet_strict:
                        _apply_ratchet()
                        perf.lap(PF.RATCHET)

                # Strict ratchet: every iteration is eligible.
                if ratchet_strict:
                    _apply_ratchet()
                    perf.lap(PF.RATCHET)

                if delta_log.due(iteration):
                    _report = _close_epoch()
                    perf.lap(PF.EPOCH)
                    # Re-anchoring waits for the opening of the run to settle
                    # -- the penalties there are the starting plan's, not the
                    # run's -- and stops at the guide point, so the last part
                    # of the run anneals on one fixed objective rather than
                    # chasing a moving one as the temperature goes to nothing.
                    if (_report is not None and reanchor_mode != "off"
                            and iteration > _reanchor_from
                            and iteration < _reanchor_until):
                        _reanchor_now(_report)
                        perf.lap(PF.REANCHOR)

                _now = time.time()
                if _now - _last_map_time >= map_render_interval:
                    self.state.update(map_needs_update=True)
                    _last_map_time = _now
                    perf.lap(PF.STATE_UPDATE)

                if iteration % 100 == 0:
                    elapsed = time.time() - self.state.start_time
                    ips = iteration / elapsed if elapsed > 0 else 0
                    temp_str = f", temp={ann.temperature:.3f}" if ann else ""
                    # The score is the user's own; a re-anchored run also says
                    # what it is steering on, because that is the number the
                    # temperature is a scale on.
                    steer_str = ("" if steer_config is base_config else
                                 f" (steering {current_ps.total:.1f})")
                    log.info(
                        f"Iter {iteration}: score={_current_base:.1f}"
                        f"{steer_str} "
                        f"(cuts={current_ps.cut_edges}), {ips:.1f} IPS{temp_str}"
                    )
                    perf.lap(PF.LOG)

            log.info(f"Completed {max_iterations} iterations")
            _close_epoch()
            _rule_finish()
            self.state.update(
                status=AlgorithmStatus.COMPLETED,
                status_message=f"Completed {max_iterations} iterations",
                end_time=time.time(),
                map_needs_update=True,
            )

        except Exception as e:
            # The status goes first, with the time the run stopped: the
            # interface reads both to stop presenting the run as live, and
            # without `end_time` it went on dividing the iteration count by a
            # clock that kept running, showing a rate falling toward zero as
            # if the run were still going. Setting it before the crash log
            # also means a crash log that itself fails cannot leave the run
            # looking alive.
            message = f"{type(e).__name__}: {e}"
            self.state.update(
                status=AlgorithmStatus.ERROR,
                error_message=message,
                end_time=time.time(),
            )
            log.error(f"Algorithm error: {e}", exc_info=True)
            try:
                from mosaic.crash import write_crash_log
                crash_path = write_crash_log(
                    e,
                    context={
                        "phase": "run_algorithm",
                        "iteration": locals().get("iteration", "?"),
                        "max_iterations": locals().get("max_iterations", "?"),
                    },
                )
            except Exception:
                log.warning("Could not write the crash log", exc_info=True)
            else:
                self.state.update(
                    error_message=f"{message}  (log: {crash_path})")
        finally:
            if epoch_csv is not None:
                epoch_csv.close()
            # A final row however the run ended -- finished, stopped, reset
            # while paused, or failed -- so the last stretch before a crash is
            # on disk. A diagnostic must never mask the error it is recording.
            try:
                perf.close(**_perf_gauges())
            except Exception:
                log.debug("could not close the performance log", exc_info=True)
