"""Map style: four lines, each with its own width and colour."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest

from mosaic.gui import map_style
from mosaic.gui.map_style import (
    MapStyle,
    boundary_distance,
    clamp_width,
    default_colors,
    line_label,
    line_reach,
    paint,
    singular,
    stroke,
)
from mosaic.gui.map_view import MapView
from mosaic.gui.theme import PALETTES

ROOT = Path(__file__).resolve().parents[1]
RED = (255, 0, 0)


def _canvas():
    rgba = np.full((21, 21, 4), 200, dtype=np.uint8)
    mask = np.zeros((21, 21), dtype=bool)
    mask[:, 10] = True                      # one vertical one-pixel line
    return rgba, mask


def _profile(rgba):
    """Red-ness across the middle row: 1 where solid red, 0 where untouched."""
    row = rgba[10, :, :3].astype(float)
    return np.round((200 - row[:, 1]) / 200, 2)


# ── stroke ───────────────────────────────────────────────────────────────────

def test_width_zero_draws_nothing():
    rgba, mask = _canvas()
    before = rgba.copy()
    stroke(rgba, mask, 0.0, RED)
    stroke(rgba, mask, -1.0, RED)
    assert (rgba == before).all()


@pytest.mark.parametrize("width", [1, 2, 2.5, 3, 5, 8])
def test_a_line_puts_down_its_width_in_ink_centred(width):
    rgba, mask = _canvas()
    stroke(rgba, mask, width, RED)
    profile = _profile(rgba)
    assert profile.sum() == pytest.approx(width, abs=0.02)
    assert (profile == profile[::-1]).all()          # centred on column 10
    assert profile[10] == 1


def test_a_width_under_one_is_one_faint_pixel():
    rgba, mask = _canvas()
    stroke(rgba, mask, 0.5, RED)
    profile = _profile(rgba)
    assert (profile > 0).sum() == 1 and 0 < profile.max() < 1


def test_wider_is_never_lighter():
    ink = []
    for width in np.arange(0, 8.01, 0.25):
        rgba, mask = _canvas()
        stroke(rgba, mask, float(width), RED)
        ink.append(_profile(rgba).sum())
    assert ink == sorted(ink)
    assert ink[0] == 0 and ink[-1] == pytest.approx(8.0)


def test_alpha_is_left_alone():
    rgba, mask = _canvas()
    stroke(rgba, mask, 3.5, RED)
    assert (rgba[..., 3] == 200).all()


# ── Boundaries ───────────────────────────────────────────────────────────────

def _boundary_ink(labels, width):
    """Coverage of a line drawn along the edges between labels."""
    h, v = MapView._label_edges(labels)
    rgba = np.zeros(labels.shape + (4,), dtype=np.uint8)
    paint(rgba, boundary_distance(h, v, line_reach(width)), width, (255, 255, 255))
    return rgba[..., 0] / 255.0


def test_a_boundary_line_sits_on_the_edge_not_beside_it():
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[20:] = 1
    column = _boundary_ink(labels, 2.0)[:, 20]
    assert column[19] == column[20] == pytest.approx(1.0)
    assert column.sum() == pytest.approx(2.0, abs=0.02)


@pytest.mark.parametrize("width", [1.0, 2.5, 5.0])
def test_a_boundary_line_weighs_the_same_at_every_angle(width):
    n = 160
    i, j = np.mgrid[0:n, 0:n]
    box = (slice(40, 120), slice(40, 120))
    straight = _boundary_ink((i < n // 2).astype(np.int32), width)[box].sum() / 80
    diagonal = _boundary_ink((i + j < n).astype(np.int32), width)[box].sum() / (80 * 2 ** 0.5)
    assert straight == pytest.approx(width, rel=0.02)
    assert diagonal == pytest.approx(width, rel=0.1)


def test_no_boundary_between_a_label_and_nothing():
    labels = np.full((20, 20), -1, dtype=np.int32)
    labels[5:15, 5:15] = 0
    h, v = MapView._label_edges(labels)
    assert not h.any() and not v.any()


# ── MapStyle ─────────────────────────────────────────────────────────────────

def test_defaults_are_the_ones_in_the_design():
    style = MapStyle()
    assert style.widths == {"district": 2.5, "place": 1.5, "precinct": 0.5,
                            "outline": 2.5}
    assert all(style.colors[kind] is None for kind in map_style.KINDS)
    assert map_style.MAX_WIDTH == 8.0


def test_only_the_outline_can_be_hidden_by_width():
    assert map_style.MIN_WIDTHS == {"district": 0.25, "place": 0.25,
                                    "precinct": 0.25, "outline": 0.0}
    style = MapStyle(widths={"district": 0.0, "outline": 0.0})
    assert style.width("district") == 0.25 and style.width("outline") == 0.0
    assert clamp_width("place", 99) == 8.0


def test_default_colours_are_the_design_tokens_for_each_theme():
    dark, light = default_colors(PALETTES["dark"]), default_colors(PALETTES["light"])
    assert dark == {"district": (0xe8, 0xea, 0xf0), "place": (0xdc, 0xc8, 0x6e),
                    "precinct": (0x96, 0x9c, 0xa8), "outline": (0xe8, 0xea, 0xf0)}
    assert light == {"district": (0x1c, 0x1e, 0x22), "place": (0x8c, 0x5f, 0x00),
                     "precinct": (0x6e, 0x74, 0x7c), "outline": (0x1c, 0x1e, 0x22)}


def test_the_outline_falls_back_to_the_district_colour():
    assert MapStyle().color("outline", {"district": (1, 2, 3)}) == (1, 2, 3)


def test_an_unchosen_colour_follows_the_theme_and_a_chosen_one_does_not():
    style = MapStyle()
    dark, light = default_colors(PALETTES["dark"]), default_colors(PALETTES["light"])
    assert style.color("district", dark) != style.color("district", light)
    style.colors["district"] = (1, 2, 3)
    assert style.color("district", dark) == style.color("district", light) == (1, 2, 3)


def test_style_round_trips_through_its_saved_form():
    style = MapStyle()
    style.widths.update(district=4.0, outline=0.0)
    style.colors["place"] = (10, 20, 30)
    back = MapStyle.from_json(style.to_json())
    assert back.widths == style.widths and back.colors == style.colors


def test_a_line_saved_at_zero_comes_back_at_its_narrowest():
    back = MapStyle.from_json({"precinct": {"width": 0}})
    assert back.widths["precinct"] == 0.25


@pytest.mark.parametrize("data", [
    None, [], "x", {"district": 3}, {"district": {"width": -1}},
    {"district": {"width": 9}}, {"district": {"width": True}},
    {"place": {"color": [1, 2]}}, {"place": {"color": [1, 2, 999]}},
    {"precinct": {"color": "red"}},
])
def test_unusable_saved_values_fall_back_to_defaults(data):
    style = MapStyle.from_json(data)
    assert style.widths == map_style.DEFAULT_WIDTHS
    assert all(c is None for c in style.colors.values())


# ── Wording ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("unit, one", [
    ("cities", "city"), ("counties", "county"), ("towns", "town"),
    ("places", "place"), ("wards", "ward"), ("precincts", "precinct"),
    ("parish", "parish"), ("Cities", "City"),
])
def test_singular(unit, one):
    assert singular(unit) == one


def test_place_lines_are_named_for_the_place_unit():
    assert line_label("cities") == "City lines"
    assert line_label("counties") == "County lines"


# ── On the map ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def view():
    gdf = gpd.read_file(ROOT / "shapefiles" / "North_Carolina_Simplified.shp")
    _, county = np.unique(gdf["CTY"].values, return_inverse=True)
    raster = MapView("unused", 500, 250)
    assert raster.load(gdf, county_array=county.astype(np.int32))
    order = np.argsort(gdf.geometry.bounds["minx"].values)
    assignment = np.empty(len(gdf), dtype=np.int32)
    assignment[order] = np.arange(len(gdf)) * 5 // len(gdf)
    raster.line_colors = {"district": (255, 0, 0), "place": (0, 255, 0),
                          "precinct": (0, 0, 255), "outline": (255, 255, 0)}
    return raster, assignment


def _draw(view, assignment, *, districts=True, places=True, precincts=True,
          colors=None, **widths):
    view.style = MapStyle(widths={"district": 2.0, "place": 2.0, "precinct": 2.0,
                                  "outline": 0.0, **widths})
    view.style.colors.update(colors or {})
    view.show_district_lines = districts
    view.county_overlay = places
    view.precinct_overlay = precincts
    view.splits_view = False
    try:
        return view.compose_rgba(assignment, 5)[..., :3].astype(np.int32)
    finally:
        view.show_district_lines = True


def _ink(view, assignment, kind, **kw):
    """Per-pixel coverage of one line: it drawn black, then white."""
    black = _draw(view, assignment, colors={kind: (0, 0, 0)}, **kw)
    white = _draw(view, assignment, colors={kind: (255, 255, 255)}, **kw)
    return (white - black).mean(axis=-1) / 255.0


def _count(frame, rgb):
    return int((frame == rgb).all(axis=-1).sum())


@pytest.mark.parametrize("kind, switch", [
    ("district", "districts"), ("place", "places"), ("precinct", "precincts")])
def test_each_line_is_hidden_by_its_own_control(view, kind, switch):
    raster, assignment = view
    assert _ink(raster, assignment, kind).sum() > 100
    assert _ink(raster, assignment, kind, **{switch: False}).sum() == 0


def test_the_outline_is_hidden_by_width_zero(view):
    raster, assignment = view
    assert _ink(raster, assignment, "outline", outline=2.0).sum() > 100
    assert _ink(raster, assignment, "outline", outline=0.0).sum() == 0


def test_each_line_takes_its_own_width(view):
    raster, assignment = view
    for kind in ("district", "place", "precinct", "outline"):
        others = {k: 0.25 for k in ("district", "place", "precinct") if k != kind}
        thin = _ink(raster, assignment, kind, **others, **{kind: 1.0}).sum()
        thick = _ink(raster, assignment, kind, **others, **{kind: 3.0}).sum()
        assert thin > 50, kind
        assert thick > thin * 2.2, kind


def test_a_chosen_colour_replaces_the_default(view):
    raster, assignment = view
    frame = _draw(raster, assignment, places=False, precincts=False,
                  colors={"district": (12, 34, 56)})
    assert _count(frame, (12, 34, 56)) > 100 and _count(frame, (255, 0, 0)) == 0


def test_district_borders_draw_over_precinct_lines(view):
    """Layer order from docs/design/map.md."""
    raster, assignment = view
    alone = _draw(raster, assignment, places=False, precincts=False)
    both = _draw(raster, assignment, places=False)
    red = (alone == (255, 0, 0)).all(axis=-1)
    assert red.sum() > 100
    assert (both[red] == (255, 0, 0)).all()


def test_a_place_line_shows_down_the_middle_of_a_district_border(view):
    """Where a district border follows a county line, both read."""
    raster, assignment = view
    frame = _draw(raster, assignment, district=4.0, place=1.5, precincts=False)
    no_places = _draw(raster, assignment, district=4.0, places=False, precincts=False)
    red = (no_places == (255, 0, 0)).all(axis=-1)
    # Some fully red border pixels now carry the place colour.
    greenish = red & (frame[..., 1] > 100)
    assert greenish.sum() > 20
    # And the border still shows either side of it.
    assert ((frame == (255, 0, 0)).all(axis=-1) & red).sum() > red.sum() * 0.3


def test_exports_scale_every_line(view):
    raster, assignment = view
    one = _ink(raster, assignment, "district", places=False, precincts=False).sum()
    raster.line_scale = 2.0
    two = _ink(raster, assignment, "district", places=False, precincts=False).sum()
    raster.line_scale = 1.0
    assert two == pytest.approx(one * 2, rel=0.1)


def test_export_line_scale_is_continuous():
    from mosaic.gui.app.export_mixin import export_line_scale
    scales = [export_line_scale(s) for s in (0.5, 1, 2, 3, 4, 6)]
    assert scales == [1.0, 1.0, 1.5, 2.0, 2.5, 3.5]


def test_exports_take_the_style_and_light_colours():
    from mosaic.gui.app import export_mixin
    text = Path(export_mixin.__file__).read_text(encoding="utf-8")
    assert "offscreen.style = src.style" in text
    assert "offscreen.line_colors = _export_line_colors()" in text
    assert export_mixin._export_line_colors() == default_colors(PALETTES["light"])
    # The PDF's stroke widths follow the style too, at the old default weights.
    assert export_mixin._PT_PER_PX * 2.5 == pytest.approx(0.75)


def test_presets_do_not_carry_map_style():
    from mosaic.presets import SCHEMA
    flat = {key for keys in SCHEMA.values() for key in keys} | set(SCHEMA)
    assert not any("line" in k or "border" in k or "basemap" in k for k in flat)
