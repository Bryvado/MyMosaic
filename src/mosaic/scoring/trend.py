"""Two-election trend projection of district vote shares.

With two elections loaded, a district's share for a future year is projected
from how its *lean* moved between them. Lean is the district's two-party
Democratic share minus the statewide share in the same election, so a
statewide swing between the two elections is not mistaken for a local trend:

    lean_e    = s_e - V_e                         (per election e)
    slope     = (lean_new - lean_old) / (year_new - year_old)
    T         = target_year - year_new
    H         = (h / ln 2) * (1 - 2 ** (-T / h))  (h = trend half-life in years)
    projected = clip(V_target + lean_new + slope * H, 0, 1)

``H`` is the number of years of trend that are carried forward: ``T`` when the
trend does not fade (no half-life), 0 when the half-life is 0 (the newer
election's lean as it stands), and in between a trend whose yearly rate halves
every ``h`` years.

Everything here is computed from district vote tallies. Turnout weights, where
a score needs them, stay the newer election's.

A district with no votes in the newer election keeps the 0.5 the
single-election path gives it; one with no votes in the older election has no
measurable trend and is projected with slope 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from mosaic.scoring.partisan import district_dem_shares

# The three per-district shares a display can show, in selector order.
VIEWS: tuple[str, ...] = ("older", "newer", "projected")
VIEW_LABELS: dict[str, str] = {
    "older": "Older", "newer": "Newer", "projected": "Projected"}

DEFAULT_HALF_LIFE: float = 4.0
DEFAULT_YEARS_AHEAD: int = 2


@dataclass(frozen=True)
class TrendData:
    """Everything the projection needs that does not depend on the plan."""
    dem_old: np.ndarray
    gop_old: np.ndarray
    dem_new: np.ndarray
    gop_new: np.ndarray
    year_old: int
    year_new: int
    v_old: float            # statewide two-party D share, older election
    v_new: float            # ... newer election
    target_year: int
    half_life: Optional[float]   # None = no fade
    v_target: float         # statewide D share assumed for the target year
    horizon: float          # H: years of trend carried forward


def statewide_share(dem: np.ndarray, gop: np.ndarray) -> float:
    """Statewide two-party Democratic share of one election."""
    d = float(np.asarray(dem, dtype=np.float64).sum())
    g = float(np.asarray(gop, dtype=np.float64).sum())
    return d / (d + g) if d + g > 0.0 else 0.5


def horizon(years_ahead: float, half_life: Optional[float]) -> float:
    """H: how many years of trend reach the target year.

    ``half_life`` None is a straight line (H = T); 0 is no trend (H = 0).
    """
    t = float(years_ahead)
    if half_life is None:
        return t
    h = float(half_life)
    if h <= 0.0:
        return 0.0
    return (h / math.log(2.0)) * (1.0 - 2.0 ** (-t / h))


def election_order(years: Sequence[Optional[int]]) -> Optional[tuple[int, int]]:
    """(older index, newer index) for exactly two elections with different
    years; None otherwise. The later year is the newer election."""
    if len(years) != 2 or years[0] is None or years[1] is None:
        return None
    a, b = int(years[0]), int(years[1])
    if a == b:
        return None
    return (0, 1) if a < b else (1, 0)


def parse_half_life(text) -> Optional[float]:
    """A half-life as typed: blank or "none" is no fade (None), otherwise a
    number of years >= 0. Raises ValueError for anything else."""
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        value = float(text)
    else:
        s = str(text).strip().lower()
        if s in ("", "none"):
            return None
        value = float(s)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("half-life must be 0 or more years")
    return value


def format_half_life(half_life: Optional[float]) -> str:
    return "none" if half_life is None else f"{float(half_life):g}"


def resolve_trend(
    elections: Sequence[tuple[np.ndarray, np.ndarray]],
    years: Sequence[Optional[int]],
    *,
    target_year: Optional[int] = None,
    half_life: Optional[float] = DEFAULT_HALF_LIFE,
    target_share: Optional[float] = None,
) -> Optional[TrendData]:
    """Build the projection constants, or None when there are not two
    elections with distinct years.

    ``target_year`` None is the newer year + 2 and ``target_share`` None is
    the mean of the two statewide shares. A target year before the newer
    election is treated as the newer year (nothing is projected backwards).
    """
    order = election_order(years)
    if order is None or len(elections) != 2:
        return None
    old, new = order
    dem_old, gop_old = elections[old]
    dem_new, gop_new = elections[new]
    year_old, year_new = int(years[old]), int(years[new])
    v_old = statewide_share(dem_old, gop_old)
    v_new = statewide_share(dem_new, gop_new)
    if not target_year:
        target_year = year_new + DEFAULT_YEARS_AHEAD
    target_year = max(int(target_year), year_new)
    if not target_share:
        target_share = 0.5 * (v_old + v_new)
    return TrendData(
        dem_old=dem_old, gop_old=gop_old, dem_new=dem_new, gop_new=gop_new,
        year_old=year_old, year_new=year_new, v_old=v_old, v_new=v_new,
        target_year=target_year, half_life=half_life,
        v_target=float(min(1.0, max(0.0, target_share))),
        horizon=horizon(target_year - year_new, half_life),
    )


def trend_from_config(config, elections, years) -> Optional[TrendData]:
    """``resolve_trend`` with a ScoreConfig's Trend settings. Does not look at
    ``trend_enabled``: a display may show the projection the scores are not
    using."""
    return resolve_trend(
        elections, years,
        target_year=config.trend_target_year,
        half_life=config.trend_half_life,
        target_share=config.trend_statewide_share,
    )


def project(
    s_new: np.ndarray, total_new: np.ndarray,
    s_old: np.ndarray, total_old: np.ndarray,
    trend: TrendData,
) -> tuple[np.ndarray, np.ndarray]:
    """Projected share and lean trend per year, from the two elections' shares
    and two-party totals for the same units (districts, or precincts)."""
    lean_new = s_new - trend.v_new
    slope = (lean_new - (s_old - trend.v_old)) / (trend.year_new - trend.year_old)
    slope = np.where((total_new > 0) & (total_old > 0), slope, 0.0)
    projected = np.clip(trend.v_target + lean_new + slope * trend.horizon, 0.0, 1.0)
    return np.where(total_new > 0, projected, 0.5), slope


def district_trend(assignment: np.ndarray, n_districts: int,
                   trend: TrendData) -> dict[str, np.ndarray]:
    """Per-district shares for display and export.

    Keys: share_older, share_newer, share_projected, trend_per_year (all
    fractions; the trend is in share points of lean per year) and total_newer
    (the newer election's two-party votes).
    """
    s_new, t_new = district_dem_shares(
        assignment, trend.dem_new, trend.gop_new, n_districts)
    s_old, t_old = district_dem_shares(
        assignment, trend.dem_old, trend.gop_old, n_districts)
    projected, slope = project(s_new, t_new, s_old, t_old, trend)
    return {"share_older": s_old, "share_newer": s_new,
            "share_projected": projected, "trend_per_year": slope,
            "total_newer": t_new}


def precinct_projection(trend: TrendData) -> np.ndarray:
    """The same projection applied precinct by precinct, for the precinct
    results fill. Noisier than a district's: small precincts move a lot."""
    def shares(dem, gop):
        dem = np.asarray(dem, dtype=np.float64)
        total = dem + np.asarray(gop, dtype=np.float64)
        return np.divide(dem, total, out=np.full(len(dem), 0.5),
                         where=total > 0), total
    s_new, t_new = shares(trend.dem_new, trend.gop_new)
    s_old, t_old = shares(trend.dem_old, trend.gop_old)
    return project(s_new, t_new, s_old, t_old, trend)[0]
