"""
Pre-computation of geometric data needed for Polsby-Popper scoring and
county-column detection. Called once at shapefile load time.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Optional

import geopandas as gpd
import networkx as nx
import numpy as np
from numba import njit

log = logging.getLogger("mosaic")

# Candidate column names for county identifiers in common US precinct shapefiles
_COUNTY_COLS = [
    "CTY",
    "COUNTYFP20", "COUNTYFP", "COUNTY20", "COUNTY",
    "county", "CNTYFP", "CNTYFP20", "CTY_CODE", "CNTYVTD",
    "COUNTYFIPS", "CO_FIPS",
]


@dataclass
class PPData:
    """Precomputed geometry for Polsby-Popper scoring."""
    areas: np.ndarray           # (n,) float64 — precinct areas in CRS units²
    ext_perimeters: np.ndarray  # (n,) float64 — exterior perimeter (not shared with neighbours)
    edge_u: np.ndarray          # (m,) int32 — edge endpoints (global precinct indices)
    edge_v: np.ndarray          # (m,) int32
    edge_len: np.ndarray        # (m,) float64 — shared boundary length


@dataclass
class CountyData:
    """
    Precomputed constants for county-splits scoring.

    These depend only on geography, populations, ideal_pop, and tolerance —
    all of which are fixed for the lifetime of a run.  Computing them once
    and reusing across all scoring calls avoids redundant work inside the
    hot loop.
    """
    county_pops: np.ndarray   # (n_counties,) float64 — population per county
    allowances: np.ndarray    # (n_counties,) int32  — ceil(county_pop / ideal_pop)
    max_clean: int            # sum of floor(county_pop / min_district_pop)
    pops_f: np.ndarray        # (n,) float64 — populations cast to float64 once
    n_counties: int
    required: Optional[np.ndarray] = None  # (n_counties,) int64 floor(county_pop / ideal_pop)


@njit(cache=True)
def _county_district_matrix(assignment, county_ids, pops_f, n_counties, n_districts):
    """Match bincount's precinct-order sums without allocating flat indices."""
    if len(assignment) != len(county_ids) or len(assignment) != len(pops_f):
        raise ValueError("County, assignment, and population lengths must match")
    matrix = np.zeros((n_counties, n_districts), dtype=np.float64)
    for i in range(len(assignment)):
        county = county_ids[i]
        district = assignment[i]
        if county < 0 or county >= n_counties or district < 0 or district >= n_districts:
            raise ValueError("County or district index out of range")
        matrix[county, district] += pops_f[i]
    return matrix


def build_county_district_matrix(
    assignment: np.ndarray,
    county_ids: np.ndarray,
    n_districts: int,
    county_data: "CountyData",
) -> np.ndarray:
    """CxD population matrix: out[c, d] = total pop of (county c ∩ district d).

    Both county_splits and holistic_splitting use this matrix. Building it once
    in score_plan allows the scorers to share a single precinct-order
    aggregation.
    """
    return _county_district_matrix(
        assignment, county_ids, county_data.pops_f, county_data.n_counties, n_districts,
    )


def find_county_array(gdf: gpd.GeoDataFrame) -> Optional[np.ndarray]:
    """
    Scan common column names for a county identifier.
    Returns a contiguous int32 array of county indices (0..K-1) per precinct,
    or None if no county column is found.
    """
    for col in _COUNTY_COLS:
        if col in gdf.columns:
            vals = gdf[col].values
            _, ids = np.unique(vals, return_inverse=True)
            n_counties = ids.max() + 1
            log.info(f"County column '{col}': {n_counties} unique counties")
            return ids.astype(np.int32)
    log.warning(
        "No county column found in shapefile "
        f"(tried: {', '.join(_COUNTY_COLS)}). "
        "County-based scoring (County Congruence, Classic Splitting) and "
        "county-edge bias disabled."
    )
    return None


def precompute_pp_data(gdf: gpd.GeoDataFrame, graph: nx.Graph) -> Optional[PPData]:
    """
    Compute per-precinct areas, exterior perimeters, and shared edge lengths
    from the GeoDataFrame and the already-built adjacency graph. Real edges
    reuse intersection lengths from adjacency construction when available;
    virtual bridges contribute zero boundary length.

    Returns None on failure (e.g., missing/invalid geometries).

    Note: PP values are computed in the shapefile's native CRS.  If the CRS
    is geographic (degrees), the absolute PP values will reflect coordinate-space
    shape rather than true geographic compactness. Projection distortion can
    also affect relative plan rankings.
    """
    try:
        n = len(gdf)
        geoms = gdf.geometry
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*geographic CRS.*", category=UserWarning)
            areas = geoms.area.values.astype(np.float64)
            perimeters = geoms.length.values.astype(np.float64)

        edges = list(graph.edges())
        m = len(edges)

        if m == 0:
            return PPData(
                areas=areas,
                ext_perimeters=perimeters.copy(),
                edge_u=np.empty(0, dtype=np.int32),
                edge_v=np.empty(0, dtype=np.int32),
                edge_len=np.empty(0, dtype=np.float64),
            )

        edge_u = np.array([e[0] for e in edges], dtype=np.int32)
        edge_v = np.array([e[1] for e in edges], dtype=np.int32)
        edge_len = np.zeros(m, dtype=np.float64)

        geometry_array = geoms.to_numpy()
        for i, (u, v) in enumerate(edges):
            attrs = graph.edges[u, v]
            if attrs.get("virtual"):
                continue
            cached = attrs.get("shared_length")
            if cached is not None and np.isfinite(cached) and cached >= 0:
                edge_len[i] = cached
                continue
            try:
                edge_len[i] = geometry_array[u].intersection(geometry_array[v]).length
            except Exception:
                edge_len[i] = 0.0

        # Exterior perimeter = total perimeter − all shared boundary lengths
        ext_perimeters = perimeters.copy()
        np.subtract.at(ext_perimeters, edge_u, edge_len)
        np.subtract.at(ext_perimeters, edge_v, edge_len)
        np.maximum(ext_perimeters, 0.0, out=ext_perimeters)

        log.info(f"PP data precomputed: {n} precincts, {m} edges")
        return PPData(
            areas=areas,
            ext_perimeters=ext_perimeters,
            edge_u=edge_u,
            edge_v=edge_v,
            edge_len=edge_len,
        )
    except Exception as exc:
        log.warning(f"PP data precomputation failed: {exc}. Polsby-Popper disabled.")
        return None


def precompute_county_data(
    county_ids: np.ndarray,
    populations: np.ndarray,
    ideal_pop: float,
    tolerance: float,
) -> Optional[CountyData]:
    """
    Precompute county-splits constants that are fixed for the lifetime of a run.

    Returns None if county_ids is None (county scoring disabled).
    """
    if county_ids is None:
        return None
    try:
        pops_f = populations.astype(np.float64)
        n_counties = int(county_ids.max()) + 1
        county_pops = np.bincount(county_ids, weights=pops_f, minlength=n_counties)

        safe_ideal = max(float(ideal_pop), 1.0)
        allowances = np.ceil(county_pops / safe_ideal).astype(np.int32)

        min_district_pop = max(float(ideal_pop) * (1.0 - tolerance), 1.0)
        max_clean = int(np.floor(county_pops / min_district_pop).sum())

        return CountyData(
            county_pops=county_pops,
            allowances=allowances,
            max_clean=max_clean,
            pops_f=pops_f,
            n_counties=n_counties,
            required=np.floor(county_pops / safe_ideal).astype(np.int64),
        )
    except Exception as exc:
        log.warning(f"County data precomputation failed: {exc}.")
        return None
