"""How the map's lines draw: width and colour for each kind, set by the user.

Four independently styled lines -- district borders, place lines (counties,
or cities, or whatever the place column holds), precinct lines and the state
outline -- each with a width up to 8 pixels and a colour. Defaults are in
docs/design/map.md.

Each line has exactly one control that hides it: the Counties and Precincts
checkboxes, the "No outline" fill for district borders, and a width of 0 for
the state outline, which has no other switch. So only the outline's width
goes down to 0; the others stop at ``MIN_WIDTHS``.

A line is drawn by distance: every pixel is shaded by how much of it a line
of that width, centred on the boundary, would cover. The weight is the same
in every direction, the edges are smooth, and the line sits on the boundary
rather than beside it.

No Dear PyGui here. The style is saved in ``.mosaic/map_style.json`` with the
other app settings, not in presets: it is how a map looks on one machine, not
part of a scoring recipe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

KINDS = ("district", "place", "precinct", "outline")
MAX_WIDTH = 8.0
DEFAULT_WIDTHS = {"district": 2.5, "place": 1.5, "precinct": 0.5,
                  "outline": 2.5}
# The narrowest each line may be. Only the outline reaches 0, which hides it.
MIN_WIDTHS = {"district": 0.25, "place": 0.25, "precinct": 0.25,
              "outline": 0.0}
# Palette token holding each line's default colour (docs/design/tokens.json).
# The state outline starts in the district borders' colour.
COLOR_TOKENS = {"district": "map_district_line", "place": "map_place_line",
                "precinct": "map_precinct_line",
                "outline": "map_district_line"}


@dataclass
class MapStyle:
    """Width per line kind, and a colour where the user has chosen one.

    A colour of None means "the theme's default for this line", so an unstyled
    line follows a light/dark switch and an export can use the light token on
    its white page. A chosen colour is used everywhere as chosen.
    """

    widths: dict = field(default_factory=lambda: dict(DEFAULT_WIDTHS))
    colors: dict = field(default_factory=lambda: {k: None for k in KINDS})

    def width(self, kind: str) -> float:
        return clamp_width(kind, self.widths.get(kind, DEFAULT_WIDTHS[kind]))

    def color(self, kind: str, defaults: dict) -> tuple[int, int, int]:
        chosen = self.colors.get(kind)
        if chosen is not None:
            return tuple(chosen)
        # The outline takes the district border's theme colour by default.
        return tuple(defaults.get(kind, defaults["district"]))

    def to_json(self) -> dict:
        return {kind: {"width": self.width(kind),
                       "color": (list(self.colors[kind])
                                 if self.colors.get(kind) is not None else None)}
                for kind in KINDS}

    @classmethod
    def from_json(cls, data) -> "MapStyle":
        """Read a saved style, keeping the default for anything unusable."""
        style = cls()
        if not isinstance(data, dict):
            return style
        for kind in KINDS:
            entry = data.get(kind)
            if not isinstance(entry, dict):
                continue
            width = entry.get("width")
            if (isinstance(width, (int, float)) and not isinstance(width, bool)
                    and 0.0 <= width <= MAX_WIDTH):
                # A width saved as 0 before a line had its own hide control
                # comes back at that line's narrowest.
                style.widths[kind] = clamp_width(kind, width)
            color = entry.get("color")
            if (isinstance(color, (list, tuple)) and len(color) >= 3
                    and all(isinstance(c, (int, float)) and not isinstance(c, bool)
                            and 0 <= c <= 255 for c in color[:3])):
                style.colors[kind] = tuple(int(c) for c in color[:3])
        return style


def clamp_width(kind: str, width) -> float:
    """``width`` within what ``kind`` allows."""
    return min(MAX_WIDTH, max(MIN_WIDTHS[kind], float(width)))


def default_colors(palette) -> dict:
    """Each line's default colour from a theme palette."""
    return {kind: tuple(int(v) for v in getattr(palette, token)[:3])
            for kind, token in COLOR_TOKENS.items()}


def singular(unit: str) -> str:
    """"cities" -> "city", "counties" -> "county", "wards" -> "ward".

    For the "City lines" label, which names one of whatever the place column
    holds. Free text that is not a plural is returned as it is.
    """
    word = unit.strip()
    lower = word.lower()
    if lower.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if lower.endswith("s") and not lower.endswith("ss") and len(word) > 1:
        return word[:-1]
    return word


def line_label(unit: str) -> str:
    """The Map style label for place lines: "City lines", "County lines"."""
    return f"{singular(unit).capitalize()} lines"


# ── Drawing ──────────────────────────────────────────────────────────────────
#
# A distance field per line, then one shading rule for all of them. A pixel at
# distance r from a line's centre is covered by clip(w/2 + 1/2 - r, 0, 1) of a
# line w wide: whole inside, a fraction across the edge pixel, nothing beyond.
# Summed across the line that is exactly w of ink, at any angle.


def boundary_distance(h: np.ndarray, v: np.ndarray,
                      reach: float) -> np.ndarray:
    """Distance from each pixel's centre to the boundary the edges mark, out
    to ``reach`` pixels (inf beyond).

    ``h[i, j]`` marks the edge between pixels (i, j) and (i+1, j); ``v[i, j]``
    the edge between (i, j) and (i, j+1). Both are the shape of the image,
    with the last row (``h``) or column (``v``) unused.

    The boundary is taken to be the contour through the midpoints of the
    marked edges (as marching squares draws it), not the staircase of pixel
    edges itself. A straight run is then a straight line, a 45-degree
    staircase is a 45-degree line, and a line drawn over it has the same
    weight at every angle. The pixels on both sides of a boundary are
    equally far from it, so the line is centred on it.
    """
    out = np.full(h.shape, np.inf, dtype=np.float32)
    if reach > 0.0 and (h.any() or v.any()):
        _contour_distance(np.ascontiguousarray(h), np.ascontiguousarray(v),
                          float(reach), out)
    return out


@njit(cache=True)
def _segment(out, ay, ax, by, bx, reach):
    """Lower ``out`` to each pixel centre's distance from segment a-b."""
    rows, cols = out.shape
    y0 = max(0, int(np.floor(min(ay, by) - reach)))
    y1 = min(rows - 1, int(np.ceil(max(ay, by) + reach)))
    x0 = max(0, int(np.floor(min(ax, bx) - reach)))
    x1 = min(cols - 1, int(np.ceil(max(ax, bx) + reach)))
    dy, dx = by - ay, bx - ax
    length2 = dy * dy + dx * dx
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            t = 0.0
            if length2 > 0.0:
                t = ((y - ay) * dy + (x - ax) * dx) / length2
                t = min(1.0, max(0.0, t))
            py, px = ay + t * dy - y, ax + t * dx - x
            d = np.sqrt(py * py + px * px)
            if d < out[y, x]:
                out[y, x] = d


@njit(cache=True)
def _contour_distance(h, v, reach, out):
    rows, cols = h.shape
    my = np.empty(4)
    mx = np.empty(4)
    # Every corner where pixels meet, the image's own border included. The
    # four edges that end at corner (i + 1/2, j + 1/2): up, down, left, right.
    for i in range(-1, rows):
        for j in range(-1, cols):
            k = 0
            if 0 <= i < rows and 0 <= j < cols - 1 and v[i, j]:
                my[k] = i
                mx[k] = j + 0.5
                k += 1
            if 0 <= i + 1 < rows and 0 <= j < cols - 1 and v[i + 1, j]:
                my[k] = i + 1
                mx[k] = j + 0.5
                k += 1
            if 0 <= i < rows - 1 and 0 <= j < cols and h[i, j]:
                my[k] = i + 0.5
                mx[k] = j
                k += 1
            if 0 <= i < rows - 1 and 0 <= j + 1 < cols and h[i, j + 1]:
                my[k] = i + 0.5
                mx[k] = j + 1
                k += 1
            if k == 1:
                # The boundary stops here (at the map's edge, or where it
                # meets ground no line is drawn over): run it to the corner.
                _segment(out, my[0], mx[0], i + 0.5, j + 0.5, reach)
            else:
                for a in range(k):
                    for b in range(a + 1, k):
                        _segment(out, my[a], mx[a], my[b], mx[b], reach)


def centerline_distance(mask: np.ndarray) -> np.ndarray:
    """Distance from each pixel's centre to the nearest pixel of a one-pixel
    line drawn through pixel centres."""
    return _distance(mask)


def _distance(on: np.ndarray) -> np.ndarray:
    if not on.any():
        return np.full(on.shape, np.inf, dtype=np.float32)
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~on).astype(np.float32)


def line_reach(width: float) -> float:
    """How far from its centre a line ``width`` wide puts any ink."""
    return max(0.0, float(width)) / 2.0 + 0.5


def paint(rgba: np.ndarray, distance: np.ndarray, width: float, rgb) -> None:
    """Shade ``rgba`` in place with a line ``width`` pixels wide around the
    zero set of ``distance``. Width 0 (or less) draws nothing. Only RGB is
    written; alpha is left alone."""
    width = min(float(width), 64.0)
    if width <= 0.0:
        return
    reach = line_reach(width)
    near = distance < reach
    if not near.any():
        return
    alpha = np.minimum(reach - distance[near], 1.0)[:, None]
    color = np.asarray(rgb[:3], dtype=np.float32)
    under = rgba[near, :3].astype(np.float32)
    rgba[near, :3] = np.rint(under + (color - under) * alpha).astype(np.uint8)


def stroke(rgba: np.ndarray, mask: np.ndarray, width: float, rgb) -> None:
    """Draw a one-pixel-wide line mask at ``width`` pixels, centred on it."""
    if width > 0.0 and mask.any():
        paint(rgba, centerline_distance(mask), width, rgb)
