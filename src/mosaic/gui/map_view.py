"""
Choropleth district map rendered via PIL rasterisation + DPG raw texture.

Why PIL instead of DPG draw_polygon:
  DPG's draw_polygon internally calls ImGui's AddConvexPolyFilled, which
  produces incorrect fills for non-convex (concave) polygons -- the "random
  black splotches" seen on real precinct shapefiles.  PIL's ImageDraw.polygon
  uses a proper scanline fill that handles any simple polygon correctly.

Render pipeline:
  load()              -- project coords, rasterise each precinct into a
                         (H, W) int32 pixel_map for the current viewport.
                         Thread-safe; no DPG calls.
  draw_blank()        -- fill all precincts with neutral grey, upload texture.
  render_assignment() -- numpy LUT lookup to colorise pixel_map in O(W*H),
                         draw district borders, upload texture.
                         Both GUI-thread only.

Body-fill modes are mutually exclusive: district colours, precinct or district
election results, precinct or district demographics, compactness, and
population deviation. County lines, precinct lines, split highlighting,
district labels, and the export state outline are separate decorations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import dearpygui.dearpygui as dpg
import geopandas as gpd
import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont

from mosaic.excess_splits import (
    EXCESS_BINS,
    EXCESS_LINE_WIDTH,
    HATCH_SPACING,
    HATCH_WIDTH,
    PIECE_LINE_WIDTH,
    count_bin,
)
from mosaic.gui.layout import blend_fill
from mosaic.gui.map_style import MapStyle, boundary_distance, line_reach, paint

log = logging.getLogger("mosaic")

# District-label font: bundled Inter SemiBold; fall back to Arial then default.
_LABEL_FONT_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "fonts" / "inter"
    / "Inter-SemiBold.ttf"
)

_FONTS: dict = {}     # font size -> (font, use_anchor)
_STAMPS: dict = {}    # (text, font size, stroke) -> (rgba stamp, anchor x, anchor y)


def _label_font(size: int):
    """District-label font at `size`, loaded once (not per redraw)."""
    if size not in _FONTS:
        font, anchor = None, False
        for src in ((str(_LABEL_FONT_PATH),) if _LABEL_FONT_PATH.exists() else ()) \
                + ("arial.ttf",):
            try:
                font, anchor = ImageFont.truetype(src, size), True
                break
            except OSError:
                pass
        _FONTS[size] = (font or ImageFont.load_default(), anchor)
    return _FONTS[size]


def _label_stamp(text: str, size: int, stroke: int):
    """White, black-outlined label drawn once onto a transparent tile, with
    the point that lands on the label centre. Redraws blend these tiles
    instead of re-rasterising text and round-tripping the whole map
    through PIL."""
    key = (text, size, stroke)
    if key not in _STAMPS:
        font, use_anchor = _label_font(size)
        # Generous, and wide enough for a long line; cropped below.
        pad = max(4, len(text)) * size + 4 * stroke
        img = Image.new("RGBA", (pad * 2, pad * 2), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        if use_anchor:
            draw.text((pad, pad), text, fill=(255, 255, 255, 255), font=font,
                      anchor="mm", stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        else:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((pad - tw // 2, pad - th // 2), text, fill=(255, 255, 255, 255),
                      font=font, stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        arr = np.array(img, dtype=np.uint8)
        ys, xs = np.nonzero(arr[..., 3])
        y0, x0 = (int(ys.min()), int(xs.min())) if len(ys) else (pad, pad)
        y1, x1 = (int(ys.max()) + 1, int(xs.max()) + 1) if len(ys) else (pad, pad)
        _STAMPS[key] = (arr[y0:y1, x0:x1].copy(), pad - x0, pad - y0)
    return _STAMPS[key]


def _blend_stamp(rgba: np.ndarray, stamp: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend `stamp` onto opaque `rgba` with its top-left at (x, y),
    clipped to the image."""
    h, w = rgba.shape[:2]
    sh, sw = stamp.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sub = stamp[y0 - y:y1 - y, x0 - x:x1 - x]
    a = sub[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    dst = rgba[y0:y1, x0:x1, :3]
    dst[:] = (dst * (1.0 - a) + sub[..., :3] * a + 0.5).astype(np.uint8)


# District palette used for stable district identities.
_HEX = [
    "#b86e6e", "#6e6ec2", "#bbffad", "#ff6e6e", "#ffe86e",
    "#6eb7b7", "#e7ac80", "#aca3e5", "#6effff", "#ff79c2",
    "#b6ff6e", "#a7c3f5", "#f2c3b3", "#b9b96f", "#ffbe6e",
    "#6eff6e", "#9791bd", "#ffff6e", "#c6e38a", "#ffdbe1",
    "#b76e6e", "#ca9d88", "#b8ffea", "#996eb8", "#ebaec2",
    "#6e6eb7", "#6effb6", "#ecc9ec", "#bfd9bf", "#f6b7b7",
    "#f6f1be", "#ff956e", "#93aaee", "#8ae38a", "#c58ae2",
    "#ffcc6e", "#7fc0ff", "#a8e3cf", "#fff0d5", "#d38181",
    "#d2ddec", "#b5fd6e", "#ff6eff", "#df7aba", "#92ede4",
    "#ffa696", "#e9dbe9", "#f9cba5", "#e3a2a2", "#d2edf1",
]
DISTRICT_COLORS: list[tuple[int, int, int]] = [
    (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)) for h in _HEX
]

# Partisan colour scale on Dem two-party share. Both ends sit 2.0:1 against the
# black district border (relative luminance 0.05); steps are even in L* inward.
_PARTISAN_BREAKS = np.array(
    [0.00, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45,
     0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90],
    dtype=np.float64,
)
_PARTISAN_RGBA = np.array([
    [132,   0,  36, 255],  # #840024  wine
    [174,   8,  42, 255],  # #AE082A  deep red
    [218,  22,  41, 255],  # #DA1629  red
    [227,  91,  76, 255],  # #E35B4C  medium red
    [234, 133, 122, 255],  # #EA857A  light red
    [243, 170, 162, 255],  # #F3AAA2  pale red
    [252, 204, 200, 255],  # #FCCCC8  very pale red
    [204, 214, 253, 255],  # #CCD6FD  very pale blue
    [166, 187, 246, 255],  # #A6BBF6  pale blue
    [127, 159, 241, 255],  # #7F9FF1  light blue
    [ 82, 131, 240, 255],  # #5283F0  medium blue
    [ 59,  96, 241, 255],  # #3B60F1  blue
    [ 52,  48, 244, 255],  # #3430F4  deep blue
    [ 49,   0, 204, 255],  # #3100CC  blue-violet
], dtype=np.uint8)

# Demographic chart palette, group order ("white","black","latino","asian"). Hues
# sit off the partisan red/blue axis so a demographic map cannot be mistaken for a
# partisan one. Shared with the demographic score charts
# (panels_mixin) so the three never drift; each is its ramp sampled at 55% share.
_DEMOGRAPHIC_GROUPS = ("white", "black", "latino", "asian")
_DEMOGRAPHIC_RGB = {
    "white":  (183, 88,  0  ),   # orange
    "black":  (16,  126, 146),   # cyan
    "latino": (11,  133, 37 ),   # green
    "asian":  (193, 11,  225),   # magenta
}

# Demographic-overlay ramp, indexed by the dominant group's share in whole
# percent from 35 to 100. Below 35% a district is flat grey; crossing 50% snaps
# chroma from muted to full; 70-100% is compressed; the 100% end sits 2.0:1
# against the black district border.
_DEMO_GRAY = np.array([210, 210, 210], dtype=np.uint8)
_DEMO_RAMP_FLOOR = 0.35
_DEMO_RAMP_HEX = {
    "white":
        "D2D2D2 D4CBC7 D4C6BD D3C0B4 D2BAAB D2B4A3 D0AF9B CFA992 CEA38B CB9E82 CA987A "
        "C9987A CA9779 C99778 C99778 C36007 C05F0C BF5C00 BB5C06 B85B0B B75800 B35704 "
        "B0560B AE5400 AB5305 A8520B A65001 A34F06 A14D00 9E4C02 9A4B06 994900 964803 "
        "924706 914500 8D4403 8D4301 8C4200 894204 894101 884000 854004 853F01 843E00 "
        "823E04 813D01 803C00 7F3B00 7D3B02 7C3A00 7B3900 793902 783800 783700 753702 "
        "753600 743500 723502 713400 703300 6E3302 6D3200 6D3100 6C3000 6A3001 692F00 ",
    "black":
        "D2D2D2 C5CFD1 BACBD0 AFC8CE A5C4CB 9CC0CA 92BDC7 87B9C5 7DB5C2 73B1C0 69ADBD "
        "68ADBD 67ACBC 66ACBC 66ACBC 06889E 0D869B 00849A 048297 0B8095 107E92 037C90 "
        "0A7A8E 0F788B 03768A 097487 007386 067183 0B6F81 016D7F 066B7D 0A697A 016778 "
        "066576 006375 046272 006171 086070 045F6F 005E6E 075D6C 045C6B 005B6A 075A69 "
        "035968 005867 005767 045665 025665 005564 055462 025361 005260 04515F 01505E "
        "004F5D 044E5B 024D5B 004D5A 004C59 024B58 004A57 004956 024854 004753 004653 ",
    "latino":
        "D2D2D2 C8CFC8 C0CBC0 B8C8B8 B0C4B0 A9C0A8 A1BDA1 9AB99A 93B593 8BB18B 84AD84 "
        "84AD84 83AD84 82AC83 82AC82 009025 088E26 0F8B28 008A23 078824 0B8525 008421 "
        "068122 0B7F23 017E1F 057B20 0B7921 01771E 05751E 00741B 01711C 066F1D 006E1A "
        "036B1A 07691B 016818 07661A 056519 016518 006416 056319 026217 006115 056018 "
        "025F16 005E14 055D17 025C15 005B13 055A16 025914 005812 055715 025613 005512 "
        "055414 025312 005211 005210 025012 015011 004F0F 034E11 014D10 004C0E 034B10 ",
    "asian":
        "D2D2D2 D1CBD2 CFC5D1 CDBFD0 CBB9CE C8B4CD C5AECA C2A8C8 C0A2C6 BD9DC4 BA97C1 "
        "BA97C2 B996C2 B996C1 B995C1 CE16F0 CD03F0 C90EEB C614E6 C501E6 C10BE1 BD12DC "
        "BC01DC B80BD7 B413D2 B303D2 AF0CCD AC12C8 AB04C7 A70CC2 A600C2 A205BD 9E0CB9 "
        "9D00B8 9908B3 960DAF 9508AE 9403AE 920DAA 9108A9 9003A9 8D0DA5 8D08A4 8C03A4 "
        "8B00A3 8809A0 88049F 87009E 84099B 84059A 83009A 800996 7F0596 7F0095 7C0991 "
        "7C0591 7B0190 7A008F 77068C 77018B 76008A 730588 730287 720086 6F0583 6F0282 ",
}
_DEMO_RAMP = np.array(
    [[[int(h[i:i + 2], 16) for i in (0, 2, 4)]
      for h in _DEMO_RAMP_HEX[g].split()] for g in _DEMOGRAPHIC_GROUPS],
    dtype=np.uint8,
)   # (4 groups, 66 share steps, 3)

_BG_COLOR           = np.array([18,  18,  18,  255], dtype=np.uint8)
_BLANK_COLOR        = np.array([55,  55,  55,  220], dtype=np.uint8)
_SPLITS_DIM_RGBA    = np.array([28,  28,  28,  255], dtype=np.uint8)
_LEGEND_BG          = (40, 40, 44)      # opaque; the legend's text is white
# Weight of the fill under a tinted piece; the rest is the county's red.
PIECE_TINT          = 0.55


def county_split_masks(assignment, county_ids, n_districts):
    """Whole counties and split counties containing only complete districts."""
    n_counties = int(county_ids.max()) + 1
    flat = (county_ids * n_districts + assignment).astype(np.int64)
    present = np.bincount(flat, minlength=n_counties * n_districts).reshape(
        n_counties, n_districts) > 0
    touches = present.sum(axis=1)
    shared = present.sum(axis=0) > 1
    return touches <= 1, (touches > 1) & ~present[:, shared].any(axis=1)



# Compactness (Polsby-Popper 0→1): red = not compact, green = compact
_COMPACT_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_COMPACT_RGB   = np.array([
    [190, 50,  50 ],
    [210, 130, 50 ],
    [210, 200, 70 ],
    [100, 185, 85 ],
    [40,  155, 90 ],
], dtype=np.float64)

# Pop. deviation (signed %, mapped through ±_POP_DEV_MAX): blue = under, red = over
_POP_DEV_MAX   = 0.10   # clamp to ±10 %
_POP_DEV_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_POP_DEV_RGB   = np.array([
    [65,  105, 225],
    [135, 165, 225],
    [185, 185, 185],
    [225, 155, 100],
    [200, 60,  60 ],
], dtype=np.float64)

_FOUR_PI = 4.0 * np.pi


def _interp_palette(stops: np.ndarray, rgb: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Interpolate an RGB palette at positions t ∈ [0, 1]. Returns (N, 3) uint8."""
    r = np.interp(t, stops, rgb[:, 0])
    g = np.interp(t, stops, rgb[:, 1])
    b = np.interp(t, stops, rgb[:, 2])
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def _demo_ramp_rgb(shares: np.ndarray) -> np.ndarray:
    """Map (N, 4) group shares to (N, 3) RGB through the demographic ramp.

    Each row takes its largest group's ramp indexed by that group's share in
    whole percent; rows under the floor come back flat grey. Shared by the
    precinct and district overlays so the two cannot drift.
    """
    dom = shares.argmax(axis=1)
    s_dom = shares.max(axis=1)
    # The epsilon keeps a share of exactly 0.50 off the muted side of the break.
    idx = np.clip(np.floor(s_dom * 100.0 + 1e-9).astype(np.int64) - 35,
                  0, _DEMO_RAMP.shape[1] - 1)
    rgb = _DEMO_RAMP[dom, idx]
    return np.where((s_dom < _DEMO_RAMP_FLOOR)[:, None], _DEMO_GRAY, rgb)


def stable_color_mapping(
    current: np.ndarray,
    initial: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Assign stable colours greedily by precinct overlap with the initial plan.

    Districts with the largest gap between their top two overlaps choose first.

    Returns per-precinct array of colour indices in [0, k).
    """
    # k < 2 has no colours to disambiguate, and the confidence step below reads
    # s[:, 1] -- the runner-up overlap -- which does not exist on a (1, 1) array.
    if k < 2:
        return np.zeros(len(current), dtype=np.int32)
    overlap = np.bincount(
        current.astype(np.int64) * k + initial, minlength=k * k,
    ).reshape(k, k)

    s = np.sort(overlap, axis=1)[:, ::-1]
    conf = s[:, 0].astype(np.int64) - s[:, 1].astype(np.int64)

    color_map = np.arange(k, dtype=np.int32)
    taken = np.zeros(k, dtype=bool)
    # Intact districts retain their identity before other regions claim colors.
    diagonal = np.diag(overlap)
    intact = ((diagonal > 0) & (diagonal == overlap.sum(axis=0))
              & (diagonal == overlap.sum(axis=1)))
    taken[intact] = True
    for d in np.argsort(conf)[::-1]:
        if intact[d]:
            continue
        for pref in np.argsort(overlap[d])[::-1]:
            pref = int(pref)
            if not taken[pref]:
                color_map[d] = pref
                taken[pref] = True
                break

    return color_map[current]


class MapView:
    """
    Rasterises a GeoDataFrame into a per-pixel precinct lookup (pixel_map)
    at load time, then recolours it in O(W*H) numpy ops on each render.
    """

    def __init__(self, texture_tag: str, draw_w: int, draw_h: int):
        self._ttag = texture_tag
        self._w = int(draw_w)
        self._h = int(draw_h)
        self._pixel_map: Optional[np.ndarray] = None   # (H, W) int32; -1 = bg
        self._n_precincts: int = 0
        self._loaded: bool = False
        self._view_bounds = (0.0, 0.0, 1.0, 1.0)
        # Last rendered RGBA (uint8, HxWx4); cached so the GUI can save it to disk.
        self._last_rgba: Optional[np.ndarray] = None
        # Background color used outside polygon pixels; theme can override.
        self._bg_color: np.ndarray = _BG_COLOR.copy()
        # Fill for un-split counties in splits view; exports override it so the
        # dim recedes toward the (white) page instead of going near-black.
        self._splits_dim: np.ndarray = _SPLITS_DIM_RGBA.copy()
        self._splits_light = np.array([80, 80, 80, 255], dtype=np.uint8)
        self._county_array: Optional[np.ndarray] = None
        self._dem_votes: Optional[np.ndarray] = None
        self._gop_votes: Optional[np.ndarray] = None
        # With two elections: a TrendData (mosaic.scoring.trend) makes both
        # results fills show the projected share instead of _dem/_gop_votes'.
        self.partisan_trend = None
        self._vap: Optional[dict] = None
        self._pp_data = None
        self._reock_data = None
        self._populations: Optional[np.ndarray] = None
        self._precinct_centroids: Optional[np.ndarray] = None  # (N, 2) projected pixel coords
        # Geographic renumbering: (k,) 1-indexed label per stable color index,
        # or None for default stable_index+1. Label-only; colors are unaffected.
        self.district_label_map: Optional[np.ndarray] = None
        # Cache of precise label positions: (assignment_copy, [(d, cx, cy), ...]).
        # Lets a renumber (text-only change) skip the distance transform.
        self._label_centers_cache = None
        # Raw masks belong to one immutable pixel grid. Thickness and colors
        # are applied during composition, so changing either needs no rebuild.
        self._border_pixel_map = None
        self._border_counties = None
        self._border_masks = {}
        # Overlay mode flags (set by GUI callbacks)
        self.county_overlay: bool = False
        self.partisan_overlay: bool = False          # colour each precinct by its own partisan lean
        # colour by racial composition, per district and per precinct
        self.demographic_overlay: bool = False
        self.precinct_demographic_overlay: bool = False
        # colour each district by its aggregate partisan lean
        self.district_partisan_overlay: bool = False
        self.splits_view: bool = False
        self.show_district_lines: bool = True
        # colour each district by combined PP+Reock compactness
        self.compactness_view: bool = False
        self.pop_dev_view: bool = False              # colour each district by population deviation
        self.show_labels: bool = False               # show district number labels
        # True: cheap centroid; False: pole-of-inaccessibility
        self.fast_labels: bool = False
        self.precinct_overlay: bool = False          # faint white precinct boundaries
        # Excess splits (mosaic.excess_splits): outline each county touching
        # more districts than it needs, red by how many more. A line overlay,
        # drawn over everything but labels. The count comes from
        # excess_source(assignment, n_districts) -> per-county excess, which
        # the app sets; without one, nothing is drawn.
        self.excess_overlay: bool = False
        # County rule (mosaic.county_rule): outline each county with
        # violations, hatch the pieces that would have to move. Covers the
        # excess-splits layer, which is not drawn while this one is on.
        self.rule_overlay: bool = False
        # How offending pieces are marked: "hatch" or "tint" (one blended
        # layer). Both are drawn into the map's image, so they cost the same
        # in light rendering (measured: about 60 ms a refresh either way on
        # a 1100x600 North Carolina map), and hatching is kept in both modes.
        self.piece_style: str = "hatch"
        self.excess_source = None
        # County indices the County rule layer is narrowed to (a bar of the
        # County Rule Status histogram), or None for every county.
        self.rule_filter = None
        # A district picked from the County Rule view, outlined in cyan.
        self.selected_district: Optional[int] = None
        self._pending_legend = None
        # Width and colour of district borders, place lines and precinct
        # lines (mosaic.gui.map_style), set from the Map style row. The colours
        # are the theme defaults a line uses until the user picks one.
        self.style = MapStyle()
        self.line_colors = {"district": (0, 0, 0), "place": (180, 180, 180),
                            "precinct": (150, 156, 168)}
        # Scale applied to every line width and to label size. 1 on screen; an
        # export sets it from its DPI so lines keep their weight on paper.
        self.line_scale: float = 1.0
        # Alpha of the fill layer, 0-1. Lines and labels are drawn after the
        # fill and are never faded. Set from the map toolbar; exports copy it.
        self.fill_opacity: float = 1.0
        # Basemap painted for this raster (mosaic.basemap.BasemapRaster), drawn
        # under the fill when basemap_on. It belongs to one raster size and
        # view; a stale one is ignored until its replacement arrives.
        self.basemap = None
        self.basemap_on: bool = False
        self._total_bounds = None            # shapefile bounds, set by load()

    # ── Load (thread-safe, no DPG) ────────────────────────────────────────────

    def load(
        self,
        gdf: gpd.GeoDataFrame,
        county_array: Optional[np.ndarray] = None,
        dem_votes: Optional[np.ndarray] = None,
        gop_votes: Optional[np.ndarray] = None,
        pp_data=None,
        reock_data=None,
        populations: Optional[np.ndarray] = None,
        vap_data: Optional[dict] = None,
        view_bounds=None,
        cancelled=None,
    ) -> bool:
        """
        Project geometries and rasterise each precinct into pixel_map.
        Safe to call from any thread; does not touch DPG. Navigation builds a
        separate temporary view and may cancel it before installing its grid.
        """
        self._county_array = county_array
        self._dem_votes = dem_votes
        self._gop_votes = gop_votes
        self._pp_data = pp_data
        self._reock_data = reock_data
        self._populations = populations
        self._vap = vap_data
        W, H = self._w, self._h
        if cancelled is not None and cancelled():
            return False
        geometries = np.asarray(gdf.geometry.array).copy()
        bounds = gdf.total_bounds
        self._total_bounds = tuple(float(v) for v in bounds)
        gw = max(bounds[2] - bounds[0], 1e-9)
        gh = max(bounds[3] - bounds[1], 1e-9)
        scale = min(W / gw, H / gh) * 0.96
        ox = (W - gw * scale) / 2.0
        oy = (H - gh * scale) / 2.0
        b0, b1 = float(bounds[0]), float(bounds[1])
        fh = float(H)
        view = tuple(view_bounds) if view_bounds is not None else (0.0, 0.0, 1.0, 1.0)
        vx0, vy0, vx1, vy1 = view
        if not (0 <= vx0 < vx1 <= 1 and 0 <= vy0 < vy1 <= 1):
            raise ValueError("Invalid map viewport")
        sx, sy = vx1 - vx0, vy1 - vy0

        def project(coords):
            # Keep the scalar operation order: pixel rounding must not change.
            pts = np.empty((len(coords), 2), dtype=np.float64)
            pts[:, 0] = ((coords[:, 0] - b0) * scale + ox - vx0 * W) / sx
            pts[:, 1] = (fh - ((coords[:, 1] - b1) * scale + oy) - vy0 * H) / sy
            return pts

        # Cheap geometry bounds rejection, no spatial index or tile cache.
        crop_left = b0 + (vx0 * W - ox) / scale
        crop_right = b0 + (vx1 * W - ox) / scale
        crop_bottom = b1 + (H - vy1 * H - oy) / scale
        crop_top = b1 + (H - vy0 * H - oy) / scale
        visible = np.isin(shapely.get_type_id(geometries), [3, 6])
        if view != (0.0, 0.0, 1.0, 1.0):
            boxes = shapely.bounds(geometries)
            visible &= ((boxes[:, 2] >= crop_left) & (boxes[:, 0] <= crop_right)
                        & (boxes[:, 3] >= crop_bottom) & (boxes[:, 1] <= crop_top))
        precinct_ids = np.flatnonzero(visible)

        img = Image.new("I", (W, H), -1)
        draw = ImageDraw.Draw(img)

        # Batch GEOS extraction and NumPy projection, not individual Python
        # points. Input ring order is preserved.
        # Small transient batches also bound memory and cancellation latency.
        for start in range(0, len(precinct_ids), 64):
            if cancelled is not None and cancelled():
                return False
            ids = precinct_ids[start:start + 64]
            parts, parents = shapely.get_parts(geometries[ids], return_index=True)
            rings = shapely.get_exterior_ring(parts)
            counts = shapely.get_num_coordinates(rings)
            points = project(shapely.get_coordinates(rings))
            offset = 0
            for parent, count in zip(parents, counts):
                end = offset + int(count)
                if count >= 4:
                    # The closing coordinate repeats the first and is omitted
                    # from the points passed to ImageDraw.
                    draw.polygon(points[offset:end - 1].ravel().tolist(),
                                 fill=int(ids[parent]))
                offset = end

        # Precompute precinct centroids in pixel coordinates for label placement
        centroids = np.empty((len(geometries), 2), dtype=np.float64)
        for start in range(0, len(geometries), 256):
            if cancelled is not None and cancelled():
                return False
            batch = geometries[start:start + 256]
            centers = shapely.centroid(batch)
            coords = np.column_stack((shapely.get_x(centers), shapely.get_y(centers)))
            projected = project(coords)
            projected[shapely.is_missing(batch) | shapely.is_empty(batch)] = 0.0
            centroids[start:start + len(batch)] = projected
        if cancelled is not None and cancelled():
            return False
        self._pixel_map = np.array(img, dtype=np.int32)
        self._n_precincts = len(gdf)
        self._precinct_centroids = centroids
        self._clear_raster_caches()

        self._loaded = True
        self._view_bounds = view
        return True

    def projection(self):
        """The shapefile-to-pixel transform of the loaded raster, for painting
        a basemap that lines up with it. None before a map is loaded."""
        from mosaic.basemap import Projection

        if not self._loaded or self._total_bounds is None:
            return None
        return Projection(self._total_bounds, self._w, self._h,
                          tuple(self._view_bounds))

    def fit_fraction(self, geo_bounds):
        """(x0, y0, x1, y1) of shapefile bounds as fractions of the fitted,
        unzoomed image, y down: the coordinates a MapViewport uses. None
        before a map is loaded."""
        if self._total_bounds is None:
            return None
        b0, b1, b2, b3 = self._total_bounds
        W, H = float(self._w), float(self._h)
        gw, gh = max(b2 - b0, 1e-9), max(b3 - b1, 1e-9)
        scale = min(W / gw, H / gh) * 0.96
        ox, oy = (W - gw * scale) / 2.0, (H - gh * scale) / 2.0
        minx, miny, maxx, maxy = geo_bounds
        x0 = ((minx - b0) * scale + ox) / W
        x1 = ((maxx - b0) * scale + ox) / W
        y0 = (H - ((maxy - b1) * scale + oy)) / H
        y1 = (H - ((miny - b1) * scale + oy)) / H
        return (x0, y0, x1, y1)

    def _basemap_for_frame(self):
        """The basemap, if it is on and was painted for exactly this raster."""
        base = self.basemap
        if not self.basemap_on or base is None:
            return None
        if base.key != (self._w, self._h, tuple(self._view_bounds)):
            return None
        return base

    def _fill_over_basemap(self, rgba: np.ndarray, base) -> None:
        """Layers 1-3 of docs/design/map.md, in place: the basemap everywhere,
        and the fill composited over it at the fill opacity where there are
        precincts. Outside them the basemap shows as context."""
        inside = self._pixel_map >= 0
        a = min(1.0, max(0.0, self.fill_opacity))
        ground = base.rgb.astype(np.float32)
        fill = rgba[..., :3].astype(np.float32)
        mixed = np.where(inside[..., None], ground + (fill - ground) * a, ground)
        rgba[..., :3] = np.rint(mixed).astype(np.uint8)
        rgba[..., 3] = 255

    @staticmethod
    def _basemap_names(rgba: np.ndarray, base) -> None:
        """Place names over everything drawn so far, in place."""
        if base.labels is None:
            return
        alpha = base.labels[..., 3:4].astype(np.float32) / 255.0
        rgba[..., :3] = np.rint(
            rgba[..., :3] * (1.0 - alpha) + base.labels[..., :3] * alpha
        ).astype(np.uint8)

    # ── DPG upload helpers (GUI thread only) ──────────────────────────────────

    @staticmethod
    def _to_dpg(rgba: np.ndarray) -> np.ndarray:
        return (rgba.astype(np.float32) * (1.0 / 255.0)).ravel()

    def _colorise(self, lut: np.ndarray) -> np.ndarray:
        pm = self._pixel_map
        safe = np.where(pm >= 0, pm, self._n_precincts)
        return lut[safe]

    def _build_partisan_lut(self) -> np.ndarray:
        """Per-precinct RGBA LUT using the partisan palette."""
        n = self._n_precincts
        if self.partisan_trend is not None:
            from mosaic.scoring.trend import precinct_projection
            shares = precinct_projection(self.partisan_trend)
        else:
            dem = self._dem_votes.astype(np.float64)
            gop = self._gop_votes.astype(np.float64)
            total = dem + gop
            shares = np.divide(dem, total, out=np.full(len(dem), 0.5), where=total > 0)
        shares_clamped = np.clip(shares, 0.0, 1.0)
        idx = np.searchsorted(_PARTISAN_BREAKS, shares_clamped, side="right") - 1
        idx = np.clip(idx, 0, len(_PARTISAN_RGBA) - 1)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n] = _PARTISAN_RGBA[idx]
        lut[n] = self._bg_color
        return lut

    def _build_district_partisan_lut(
        self, assignment: np.ndarray, n_districts: int,
    ) -> np.ndarray:
        """Per-precinct LUT coloured by the district's aggregate dem share."""
        n = self._n_precincts
        dem_d = np.bincount(assignment,
                            weights=self._dem_votes.astype(np.float64),
                            minlength=n_districts)
        gop_d = np.bincount(assignment,
                            weights=self._gop_votes.astype(np.float64),
                            minlength=n_districts)
        total_d = dem_d + gop_d
        shares_d = np.divide(dem_d, total_d, out=np.full(len(dem_d), 0.5), where=total_d > 0)
        if self.partisan_trend is not None:
            from mosaic.scoring.trend import district_trend
            shares_d = district_trend(
                assignment, n_districts, self.partisan_trend)["share_projected"]
        idx_d = np.searchsorted(_PARTISAN_BREAKS, np.clip(shares_d, 0.0, 1.0),
                                side="right") - 1
        idx_d = np.clip(idx_d, 0, len(_PARTISAN_RGBA) - 1)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n] = _PARTISAN_RGBA[idx_d[assignment]]
        lut[n] = self._bg_color
        return lut

    def _build_demographic_lut(self, assignment: np.ndarray, n_districts: int) -> np.ndarray:
        """Per-precinct RGBA coloured by each DISTRICT's racial composition: the
        district takes its largest group's ramp, indexed by that group's share --
        grey below 35%, muted up to 50%, full chroma above. orange=White,
        cyan=Black, green=Latino, magenta=Asian.

        The precinct-level variant is provided by
        ``_build_precinct_demographic_lut``."""
        n = self._n_precincts
        vap = self._vap
        tot_d = np.bincount(assignment, weights=np.asarray(vap["total"], dtype=np.float64),
                            minlength=n_districts)
        denom_d = np.where(tot_d > 0, tot_d, 1.0)
        shares_d = np.stack([
            np.bincount(assignment, weights=np.asarray(vap[g], dtype=np.float64),
                        minlength=n_districts) / denom_d
            for g in _DEMOGRAPHIC_GROUPS], axis=1)
        rgb_d = _demo_ramp_rgb(shares_d)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n, :3] = rgb_d[assignment]
        lut[:n, 3] = 255
        lut[n] = self._bg_color
        return lut

    def _build_precinct_demographic_lut(self) -> np.ndarray:
        """Per-precinct RGBA from each PRECINCT's own racial composition, on the
        same ramp the district overlay uses."""
        n = self._n_precincts
        vap = self._vap
        tot = np.asarray(vap["total"], dtype=np.float64)
        denom = np.where(tot > 0, tot, 1.0)
        shares = np.stack([np.asarray(vap[g], dtype=np.float64) / denom
                           for g in _DEMOGRAPHIC_GROUPS], axis=1)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n, :3] = _demo_ramp_rgb(shares)
        lut[:n, 3] = 255
        lut[n] = self._bg_color
        return lut

    def _build_compactness_lut(self, assignment: np.ndarray, n_districts: int) -> np.ndarray:
        """Per-precinct LUT coloured by each district's combined compactness: a
        50/50 blend of raw Polsby-Popper and Reock values. This display blend is
        not the optimizer's band-normalized Compactness penalty. Falls back to
        Polsby-Popper alone if Reock data is absent."""
        n = self._n_precincts
        pd = self._pp_data
        dist_area  = np.bincount(assignment, weights=pd.areas,
                                  minlength=n_districts).astype(np.float64)
        dist_perim = np.bincount(assignment, weights=pd.ext_perimeters,
                                  minlength=n_districts).astype(np.float64)
        eu, ev, elen = pd.edge_u, pd.edge_v, pd.edge_len
        if len(eu) > 0:
            eu_d = assignment[eu]
            ev_d = assignment[ev]
            is_cut = eu_d != ev_d
            if is_cut.any():
                np.add.at(dist_perim, eu_d[is_cut], elen[is_cut])
                np.add.at(dist_perim, ev_d[is_cut], elen[is_cut])
        safe_perim = np.where(dist_perim > 0, dist_perim, 1.0)
        pp_d = np.clip(_FOUR_PI * dist_area / safe_perim ** 2, 0.0, 1.0)
        if self._reock_data is not None:
            from mosaic.scoring.reock import reock_per_district
            reock_d = reock_per_district(assignment, self._reock_data, n_districts)
            compact_d = 0.5 * pp_d + 0.5 * reock_d
        else:
            compact_d = pp_d
        colors_d = _interp_palette(_COMPACT_STOPS, _COMPACT_RGB, compact_d)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n, :3] = colors_d[assignment]
        lut[:n, 3]  = 255
        lut[n] = self._bg_color
        return lut

    def _build_pop_dev_lut(self, assignment: np.ndarray, n_districts: int) -> np.ndarray:
        """Per-precinct LUT coloured by each district's population deviation from ideal."""
        n = self._n_precincts
        pop_d = np.bincount(assignment,
                            weights=self._populations.astype(np.float64),
                            minlength=n_districts)
        ideal = pop_d.mean() if pop_d.mean() > 0 else 1.0
        dev   = (pop_d - ideal) / ideal
        t     = np.clip(dev / _POP_DEV_MAX, -1.0, 1.0) * 0.5 + 0.5
        colors_d = _interp_palette(_POP_DEV_STOPS, _POP_DEV_RGB, t)
        lut = np.zeros((n + 1, 4), dtype=np.uint8)
        lut[:n, :3] = colors_d[assignment]
        lut[:n, 3]  = 255
        lut[n] = self._bg_color
        return lut

    def _line(self, rgba: np.ndarray, edges, kind: str, *,
              width: float | None = None, cache: str | None = None) -> None:
        """Stroke one kind of line over ``edges`` (h, v) at its styled width
        and colour, or at ``width`` when given.

        ``cache`` names a boundary that only changes with the pixel grid, so
        its distance field is kept and reused while the width fits in it.
        """
        width = (self.style.width(kind) if width is None else width) * self.line_scale
        if width <= 0.0:
            return
        reach = line_reach(width)
        distance = None
        if cache is not None:
            kept = self._border_masks.get(("distance", cache))
            if kept is not None and kept[0] >= reach:
                distance = kept[1]
        if distance is None:
            distance = boundary_distance(edges[0], edges[1], reach)
            if cache is not None:
                self._border_masks[("distance", cache)] = (reach, distance)
        paint(rgba, distance, width, self.style.color(kind, self.line_colors))

    @staticmethod
    def _label_edges(labels: np.ndarray):
        """(h, v): the edges between two pixels that both hold a label (>= 0)
        and hold different ones. Lines are not drawn against the outside."""
        h = np.zeros(labels.shape, dtype=bool)
        v = np.zeros(labels.shape, dtype=bool)
        h[:-1, :] = ((labels[:-1, :] != labels[1:, :])
                     & (labels[:-1, :] >= 0) & (labels[1:, :] >= 0))
        v[:, :-1] = ((labels[:, :-1] != labels[:, 1:])
                     & (labels[:, :-1] >= 0) & (labels[:, 1:] >= 0))
        return h, v

    def _county_edges(self, pm: np.ndarray):
        """Edges between pixels in different counties."""
        ca = self._county_array
        nca = len(ca)
        return self._label_edges(
            np.where(pm >= 0, ca[np.clip(pm, 0, nca - 1)], -1))

    def _county_tally(self, assignment, n_districts):
        """The app's CountyTally advanced to ``assignment``, or None."""
        if self.excess_source is None or self._county_array is None:
            return None
        tally = self.excess_source(assignment, n_districts)
        if (tally is None or tally.excess is None
                or len(tally.excess) <= int(self._county_array.max())):
            return None
        return tally

    def _pixel_counties(self):
        pm = self._pixel_map
        ca = self._county_array
        return np.where(pm >= 0, ca[np.clip(pm, 0, len(ca) - 1)], -1)

    @staticmethod
    def _region_edges(labels, flagged):
        """Edges between different labels with a flagged pixel on one side."""
        h = np.zeros(labels.shape, dtype=bool)
        v = np.zeros(labels.shape, dtype=bool)
        h[:-1, :] = ((labels[:-1, :] != labels[1:, :])
                     & (flagged[:-1, :] | flagged[1:, :]))
        v[:, :-1] = ((labels[:, :-1] != labels[:, 1:])
                     & (flagged[:, :-1] | flagged[:, 1:]))
        return h, v

    @staticmethod
    def _paint_edges(rgba, edges, width: float, rgb) -> None:
        """Paint a line along ``edges`` (h, v), working only on the box the
        edges and the line's reach cover rather than the whole image."""
        h, v = edges
        marked = h | v
        rows = np.flatnonzero(marked.any(axis=1))
        if not len(rows):
            return
        cols = np.flatnonzero(marked.any(axis=0))
        reach = line_reach(width)
        pad = int(np.ceil(reach)) + 2
        y0, y1 = max(0, rows[0] - pad), min(h.shape[0], rows[-1] + pad + 1)
        x0, x1 = max(0, cols[0] - pad), min(h.shape[1], cols[-1] + pad + 1)
        # The last row of h and column of v are unused by boundary_distance,
        # so a crop needs its own: keep the edge past the box's far side out.
        hc = h[y0:y1, x0:x1].copy()
        vc = v[y0:y1, x0:x1].copy()
        hc[-1, :] = False
        vc[:, -1] = False
        paint(rgba[y0:y1, x0:x1], boundary_distance(hc, vc, reach), width, rgb)

    def _outline_counties(self, rgba, county, counts) -> None:
        """Outline each county with a count > 0 in its bin's red, at one
        fixed width; deeper reds last, so they win where two meet."""
        bins = count_bin(counts)
        pixel_bin = np.where(county >= 0, bins[np.clip(county, 0, None)], -1)
        width = EXCESS_LINE_WIDTH * self.line_scale
        for i, (_low, _label, rgb) in enumerate(EXCESS_BINS):
            flagged = pixel_bin == i
            if flagged.any():
                self._paint_edges(rgba, self._region_edges(county, flagged),
                                  width, rgb)

    def _draw_pieces(self, rgba, assignment, tally, keep=None) -> None:
        """Each offending piece: hatched (or tinted) in its county's colour
        over the fill, and a thin outline of its own. ``keep`` (per county)
        limits it to some counties."""
        pieces = tally.pieces()
        if keep is not None:
            pieces = pieces & keep[:, None]
        if not pieces.any():
            return
        # Per precinct first, then one lookup per pixel.
        ca = self._county_array
        flag = pieces[ca, assignment]
        if not flag.any():
            return
        pm = self._pixel_map
        n = len(ca)
        bins = count_bin(tally.violations)
        p_bin = np.append(np.where(flag, bins[ca], -1), -1).astype(np.int8)
        p_piece = np.append(np.where(flag, ca.astype(np.int64) * pieces.shape[1]
                                     + assignment, -1), -1)
        idx = np.where(pm >= 0, pm, n)
        pixel_bin = p_bin[idx]
        piece = p_piece[idx]
        width = PIECE_LINE_WIDTH * self.line_scale
        stripe = None
        for i, (_low, _label, rgb) in enumerate(EXCESS_BINS):
            mine = pixel_bin == i
            if not mine.any():
                continue
            if self.piece_style == "hatch":
                if stripe is None:
                    yy, xx = np.ogrid[:pm.shape[0], :pm.shape[1]]
                    spacing = max(2, int(round(HATCH_SPACING * self.line_scale)))
                    thick = max(1, int(round(HATCH_WIDTH * self.line_scale)))
                    stripe = (xx + yy) % spacing < thick
                rgba[mine & stripe, :3] = rgb
            else:
                rgba[mine, :3] = blend_fill(rgba[mine, :3], np.array(rgb, np.uint8),
                                            PIECE_TINT)
            self._paint_edges(rgba, self._region_edges(piece, mine), width, rgb)

    def _draw_county_layers(self, rgba, assignment, n_districts) -> None:
        """The County rule layer, or Excess splits when only it is on (the
        rule's layer covers it), and the legend for whichever is drawn."""
        tally = self._county_tally(assignment, n_districts)
        if tally is None:
            return
        county = self._pixel_counties()
        if self.rule_overlay:
            keep = None
            viol = tally.violations
            notes = []
            if self.rule_filter is not None:
                keep = np.zeros(len(viol), dtype=bool)
                idx = [c for c in self.rule_filter if 0 <= c < len(viol)]
                keep[idx] = True
                viol = np.where(keep, viol, 0)
                notes.append(f"Showing {int((viol > 0).sum())} of "
                             f"{int((tally.violations > 0).sum())} counties")
            if tally.V > 0:
                self._draw_pieces(rgba, assignment, tally, keep)
                self._outline_counties(rgba, county, viol)
            if self.excess_overlay:
                notes.append("Excess splits not drawn")
            self._pending_legend = dict(
                total_text=f"V = {tally.V}", pieces=True,
                note="; ".join(notes) or None)
        else:
            total = int(tally.excess.sum())
            if total > 0:
                self._outline_counties(rgba, county, tally.excess)
            self._pending_legend = dict(total_text=f"Total excess {total}")

    def _draw_selected(self, rgba, assignment) -> None:
        d = self.selected_district
        if d is None:
            return
        pm = self._pixel_map
        district = np.where(pm >= 0, assignment[np.clip(pm, 0, len(assignment) - 1)], -1)
        mine = district == d
        if not mine.any():
            return
        edges = self._region_edges(district, mine)
        width = 3.0 * self.line_scale
        self._paint_edges(rgba, edges, width + 2, (0, 0, 0))
        self._paint_edges(rgba, edges, width, (0, 230, 255))

    def _legend(self, rgba, total_text: str, *, pieces: bool = False,
                note: str | None = None) -> None:
        """Swatches 1, 2, 3+ (and the hatch, with ``pieces``) and the total,
        on an opaque box in the bottom-left corner."""
        scale = max(1, int(round(self.line_scale)))
        size, sw, pad = 12 * scale, 12 * scale, 6 * scale
        swatches = [(label, rgb, False) for _low, label, rgb in EXCESS_BINS]
        if pieces:
            swatches.append(("piece to move", EXCESS_BINS[1][2], True))
        lines = [_label_stamp(total_text, size, scale)]
        if note:
            lines.append(_label_stamp(note, size, scale))
        stamps = [_label_stamp(t, size, scale) for t, _rgb, _h in swatches]
        row_w = sum(sw + 3 * scale + st[0].shape[1] + pad for st in stamps)
        box_w = max([row_w] + [st[0].shape[1] for st in lines]) + 2 * pad
        line_h = max(sw, size + 4 * scale)
        box_h = (1 + len(lines)) * line_h + (2 + len(lines)) * pad
        h, w = rgba.shape[:2]
        x0, y1 = pad, h - pad
        y0 = max(0, y1 - box_h)
        x1 = min(w, x0 + box_w)
        rgba[y0:y1, x0:x1, :3] = _LEGEND_BG
        x = x0 + pad
        cy = y0 + pad + line_h // 2
        for (stamp, _ax, _ay), (_t, rgb, hatch) in zip(stamps, swatches):
            ys, xs = slice(cy - sw // 2, cy - sw // 2 + sw), slice(x, x + sw)
            if hatch:
                box = rgba[ys, xs, :3]
                yy, xx = np.indices(box.shape[:2])
                box[(xx + yy) % HATCH_SPACING < HATCH_WIDTH] = rgb
            else:
                rgba[ys, xs, :3] = rgb
            x += sw + 3 * scale
            _blend_stamp(rgba, stamp, x, cy - stamp.shape[0] // 2)
            x += stamp.shape[1] + pad
        for stamp, _ax, _ay in lines:
            cy += line_h + pad
            _blend_stamp(rgba, stamp, x0 + pad, cy - stamp.shape[0] // 2)

    def _clear_raster_caches(self):
        """Release positions and border masks when replacing the pixel grid."""
        self._label_centers_cache = None
        self._border_pixel_map = None
        self._border_counties = None
        self._border_masks = {}

    def _static_edges(self, kind):
        """Edges of a boundary that depends only on the pixel grid (and, for
        counties, the county ids); built on first use and reused.

        Pixel grids are replaced on load, zoom, and resize, never edited in
        place. County IDs are compared with a snapshot to detect value edits.
        District borders depend on the current assignment and are not cached.
        """
        pm = self._pixel_map
        if self._border_pixel_map is not pm:
            self._border_masks.clear()
            self._border_pixel_map = pm
            self._border_counties = None
        if kind == "county":
            ca = self._county_array
            if not np.array_equal(self._border_counties, ca):
                self._border_masks.pop(kind, None)
                self._border_masks.pop(("distance", kind), None)
                self._border_counties = ca.copy()
        if kind not in self._border_masks:
            if kind == "county":
                edges = self._county_edges(pm)
            elif kind == "precinct":
                edges = self._label_edges(pm)
            elif kind == "state":
                valid = pm >= 0
                h = np.zeros(pm.shape, dtype=bool)
                v = np.zeros(pm.shape, dtype=bool)
                h[:-1, :] = valid[:-1, :] != valid[1:, :]
                v[:, :-1] = valid[:, :-1] != valid[:, 1:]
                edges = (h, v)
            else:
                raise ValueError(f"Unknown border kind: {kind}")
            self._border_masks[kind] = edges
        return self._border_masks[kind]

    def draw_blank(self) -> None:
        """Upload neutral-grey map (all precincts same colour). GUI thread."""
        if not self._loaded:
            return
        n = self._n_precincts
        lut = np.full((n + 1, 4), _BLANK_COLOR, dtype=np.uint8)
        lut[n] = self._bg_color
        rgba = self._colorise(lut)
        base = self._basemap_for_frame()
        if base is not None:
            self._fill_over_basemap(rgba, base)
            self._basemap_names(rgba, base)
        self._last_rgba = rgba
        dpg.set_value(self._ttag, self._to_dpg(rgba))

    def wipe(self) -> None:
        """Clear the canvas and drop all loaded geometry and render caches."""
        bg = np.full((self._h, self._w, 4), self._bg_color, dtype=np.uint8)
        dpg.set_value(self._ttag, self._to_dpg(bg))
        self._loaded = False
        self._pixel_map = None
        self._last_rgba = None
        self._n_precincts = 0
        self._view_bounds = (0.0, 0.0, 1.0, 1.0)
        self._county_array = None
        self._dem_votes = None
        self._gop_votes = None
        self.partisan_trend = None
        self._vap = None
        self._pp_data = None
        self._reock_data = None
        self._populations = None
        self._precinct_centroids = None
        self._clear_raster_caches()

    def render_assignment(
        self,
        assignment: np.ndarray,
        n_districts: int,
        initial: Optional[np.ndarray] = None,
    ) -> None:
        """Compose the current frame's rgba and upload to DPG. GUI thread only."""
        rgba = self.compose_rgba(assignment, n_districts, initial)
        if rgba is None:
            return
        self._last_rgba = rgba
        dpg.set_value(self._ttag, self._to_dpg(rgba))

    def compose_rgba(
        self,
        assignment: np.ndarray,
        n_districts: int,
        initial: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        Build the colourised RGBA frame without uploading. Returns None if the
        view isn't loaded or the assignment doesn't match.
        Draw fills, county borders, precinct borders, district borders, the state
        outline, and labels in that order.
        """
        if not self._loaded:
            return None

        # An assignment must align one-to-one with the loaded precinct rows.
        # Skip mismatched input rather than indexing outside the array.
        if len(assignment) != self._n_precincts:
            log.warning(
                f"MapView render skipped: assignment length {len(assignment)} "
                f"does not match loaded precincts {self._n_precincts}. "
                "Map is stale; reload the shapefile."
            )
            return None

        pm = self._pixel_map
        n = self._n_precincts
        shared_colors = None

        # ── Base colorization ─────────────────────────────────────────────────
        if self.partisan_overlay and self._dem_votes is not None:
            lut = self._build_partisan_lut()
        elif self.district_partisan_overlay and self._dem_votes is not None:
            lut = self._build_district_partisan_lut(assignment, n_districts)
        elif self.compactness_view and self._pp_data is not None:
            lut = self._build_compactness_lut(assignment, n_districts)
        elif self.pop_dev_view and self._populations is not None:
            lut = self._build_pop_dev_lut(assignment, n_districts)
        elif self.precinct_demographic_overlay and self._vap is not None:
            lut = self._build_precinct_demographic_lut()
        elif self.demographic_overlay and self._vap is not None:
            lut = self._build_demographic_lut(assignment, n_districts)
        else:
            if initial is not None and len(initial) == len(assignment):
                ci = stable_color_mapping(assignment, initial, n_districts)
                shared_colors = ci
            else:
                ci = assignment
            nc = len(DISTRICT_COLORS)
            lut = np.zeros((n + 1, 4), dtype=np.uint8)
            lut[:n, :3] = np.asarray(DISTRICT_COLORS, dtype=np.uint8)[ci % nc]
            lut[:n, 3] = 255
            lut[n] = self._bg_color

        # Apply county fills per precinct before expanding to the pixel grid.
        if self.splits_view and self._county_array is not None:
            clean, contained = county_split_masks(assignment, self._county_array, n_districts)
            lut[:n][clean[self._county_array]] = self._splits_dim
            lut[:n][contained[self._county_array]] = self._splits_light
        # Fill opacity, applied to the per-precinct colours before they are
        # expanded to pixels: every fill mode ends in this one table, so one
        # blend covers them all, and everything drawn after it (borders,
        # place and precinct lines, labels) stays fully opaque.
        base = self._basemap_for_frame()
        if base is None and self.fill_opacity < 1.0:
            lut[:n, :3] = blend_fill(lut[:n, :3], self._bg_color, self.fill_opacity)
        rgba = self._colorise(lut)
        if base is not None:
            self._fill_over_basemap(rgba, base)

        # Layer order from docs/design/map.md: precinct lines, then place
        # lines, then district borders, then the state outline, each at its
        # Map style width and colour. Each line's checkbox (or fill choice)
        # is what shows or hides it; the state outline, which has none, is
        # hidden by a width of 0.

        # ── Precinct lines ───────────────────────────────────────────────────
        if self.precinct_overlay:
            self._line(rgba, self._static_edges("precinct"), "precinct",
                       cache="precinct")

        # ── Place (county or city) lines ─────────────────────────────────────
        # Splits view is about these lines, so it shows them whether or not
        # Counties is ticked.
        places = ((self.splits_view or self.county_overlay)
                  and self._county_array is not None)
        if places:
            self._line(rgba, self._static_edges("county"), "place",
                       cache="county")

        # ── District borders (over precinct boundaries) ──────────────────────
        if self.show_district_lines:
            dist_map = np.where(pm >= 0, assignment[np.clip(pm, 0, n - 1)], -1)
            district = self._label_edges(dist_map)
            self._line(rgba, district, "district")
            # Where a district border runs along a place line, the place
            # line is drawn again down its middle, narrower than the border:
            # the edge reads as both, instead of the border hiding the fact
            # that a county line is there too.
            if places:
                county = self._static_edges("county")
                shared = (district[0] & county[0], district[1] & county[1])
                if shared[0].any() or shared[1].any():
                    self._line(rgba, shared, "place",
                               width=min(self.style.width("place"),
                                         0.5 * self.style.width("district")))

        # ── State outline (above district borders so it's a clean edge) ──────
        if self.style.width("outline") > 0.0:
            self._line(rgba, self._static_edges("state"), "outline",
                       cache="state")

        # ── County layers (excess splits, county rule): above every line ─────
        # Their legend goes on last, over place names and district labels.
        self._pending_legend = None
        if self.excess_overlay or self.rule_overlay:
            self._draw_county_layers(rgba, assignment, n_districts)
        self._draw_selected(rgba, assignment)

        # ── Basemap place names: above the borders, below district labels ────
        if base is not None:
            self._basemap_names(rgba, base)

        # ── District labels (if enabled) ─────────────────────────────────────
        if self.show_labels and self._precinct_centroids is not None:
            # Compute stable label numbers (matching color assignment)
            if initial is not None and len(initial) == len(assignment):
                stable_colors = (shared_colors if shared_colors is not None else
                                 stable_color_mapping(assignment, initial, n_districts))
            else:
                stable_colors = assignment

            # Build mapping: current district -> stable label number. With a
            # geographic renumber active, the displayed number is label_map of
            # the stable color index (label-only; the color is still the stable
            # index, so renumbering moves numbers, not colors).
            lm = self.district_label_map
            use_lm = lm is not None and len(lm) == n_districts
            present, first = np.unique(assignment, return_index=True)
            dist_to_label = {}
            for d, i in zip(present.tolist(), first.tolist()):
                si = int(stable_colors[i])
                dist_to_label[d] = int(lm[si]) if use_lm else si + 1

            # Fast placement uses mean precinct centroids and can fall outside
            # a concave district. Precise placement uses a distance transform
            # to choose an interior pixel of each visible district.
            # Precise positions are reusable for the same raster and assignment:
            # renumbering changes label text, not position. Raster changes must
            # invalidate the position cache. Fast positions are recomputed.
            centers = None
            counts = None
            if not self.fast_labels and self._label_centers_cache is not None:
                c_assign, c_centers = self._label_centers_cache
                if (len(c_assign) == len(assignment)
                        and np.array_equal(c_assign, assignment)):
                    centers = c_centers
            if centers is None:
                centers = []
                if self.fast_labels:
                    pc = self._precinct_centroids
                    cnt = counts = np.bincount(assignment, minlength=n_districts)
                    sx = np.bincount(assignment, weights=pc[:, 0], minlength=n_districts)
                    sy = np.bincount(assignment, weights=pc[:, 1], minlength=n_districts)
                    for d in np.flatnonzero(cnt).tolist():
                        centers.append((d, float(sx[d] / cnt[d]), float(sy[d] / cnt[d])))
                else:
                    from scipy.ndimage import distance_transform_edt
                    pm = self._pixel_map
                    pm_valid = pm >= 0
                    # Per-pixel district id (only meaningful where pm_valid)
                    pm_safe = np.where(pm_valid, pm, 0)
                    pixel_district = assignment[pm_safe]

                    for d in range(n_districts):
                        d_mask = pm_valid & (pixel_district == d)
                        if not d_mask.any():
                            continue
                        # One background pixel around the district contains
                        # every possible nearest-zero boundary. Cropping the
                        # EDT preserves distances and row-major argmax ties.
                        rows = np.flatnonzero(d_mask.any(axis=1))
                        cols = np.flatnonzero(d_mask.any(axis=0))
                        y0 = max(0, int(rows[0]) - 1)
                        y1 = min(d_mask.shape[0], int(rows[-1]) + 2)
                        x0 = max(0, int(cols[0]) - 1)
                        x1 = min(d_mask.shape[1], int(cols[-1]) + 2)
                        # Zero-pad so the view's edge counts as boundary: when
                        # zoomed, a district cut off by the edge gets its label
                        # in the middle of its visible part, not pressed
                        # against the edge. A district fully in view already
                        # has a background ring, so its result is unchanged.
                        dist = distance_transform_edt(np.pad(d_mask[y0:y1, x0:x1], 1))
                        cy, cx = np.unravel_index(int(dist.argmax()), dist.shape)
                        centers.append((d, float(cx + x0 - 1), float(cy + y0 - 1)))
                    self._label_centers_cache = (assignment.copy(), centers)

            # Sort by approximate area (larger districts first for priority).
            # sorted() returns a new list so we never mutate the cached centers.
            areas = (counts if counts is not None else
                     np.bincount(assignment, minlength=n_districts))
            centers = sorted(centers, key=lambda c: -areas[c[0]])

            # Greedy collision avoidance — scale glyph size with line_scale
            # so labels stay legible at high-DPI exports.
            label_scale = max(1, int(round(self.line_scale)))
            font_h = 14 * label_scale
            char_w = 8 * label_scale
            placed_boxes = []
            labels_to_draw = []

            for d, cx, cy in centers:
                label = str(dist_to_label.get(d, d + 1))
                half_w = len(label) * char_w / 2 + 2
                half_h = font_h / 2 + 2
                box = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

                # Check collision
                collision = False
                for pb in placed_boxes:
                    if not (box[2] < pb[0] or box[0] > pb[2] or
                            box[3] < pb[1] or box[1] > pb[3]):
                        collision = True
                        break

                if not collision:
                    placed_boxes.append(box)
                    labels_to_draw.append((int(cx), int(cy), label))

            # Blend cached label stamps (outline scales with line_scale
            # so it stays visible against high-DPI glyphs).
            stroke_w = label_scale
            for px, py, text in labels_to_draw:
                stamp, ax, ay = _label_stamp(text, font_h, stroke_w)
                _blend_stamp(rgba, stamp, px - ax, py - ay)

        if self._pending_legend is not None:
            self._legend(rgba, **self._pending_legend)
            self._pending_legend = None
        return rgba
