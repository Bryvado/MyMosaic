"""Light rendering: when it turns on, and what it changes in the window."""

from __future__ import annotations

import dearpygui.dearpygui as dpg
import pytest

from mosaic.gui import render_mode as R
from mosaic.gui.theme import PALETTES, light_palette
from mosaic.perf import GUI as PERF_GUI


@pytest.mark.parametrize("renderer, software", [
    ("llvmpipe (LLVM 20.1.2, 256 bits)", True),
    ("softpipe", True),
    ("Gallium 0.4 on LLVMPIPE", True),
    ("NVIDIA GeForce RTX 3060/PCIe/SSE2", False),
    ("Mesa Intel(R) UHD Graphics 620 (KBL GT2)", False),
    ("", False),
])
def test_software_renderers_are_recognised(renderer, software):
    assert R.is_software_renderer(renderer) is software


@pytest.mark.parametrize("value, expected", [
    ("1", True), ("true", True), (" ON ", True),
    ("0", False), ("off", False),
    ("", None), ("maybe", None),
])
def test_environment_override(value, expected):
    assert R.env_override({R.ENV_VAR: value}) is expected
    assert R.env_override({}) is None


def test_decision_order():
    """The environment beats the saved toggle, which beats detection."""
    soft, gpu = "llvmpipe (LLVM 20.1.2, 256 bits)", "NVIDIA GeForce RTX 3060"
    assert R.decide(soft, None, None)[0] is True
    assert R.decide(gpu, None, None)[0] is False
    assert R.decide("", None, None)[0] is False       # unknown is not software
    assert R.decide(soft, None, False)[0] is False    # the user turned it off
    assert R.decide(gpu, None, True)[0] is True
    assert R.decide(gpu, True, False)[0] is True
    assert R.decide(soft, False, True)[0] is False


@pytest.mark.parametrize("name", sorted(PALETTES))
def test_light_palette_is_square_and_opaque(name):
    normal = PALETTES[name]
    light = light_palette(normal)
    for token in ("frame_rounding", "child_rounding", "popup_rounding",
                  "window_rounding", "grab_rounding", "tab_rounding",
                  "scrollbar_rounding"):
        assert getattr(light.spacing, token) == 0.0
    # Layout tokens are untouched, so nothing moves when the mode changes.
    for token in ("frame_padding", "item_spacing", "window_padding",
                  "frame_border_size", "child_border_size"):
        assert getattr(light.spacing, token) == getattr(normal.spacing, token)
    colours = [v for v in vars(light).values()
               if isinstance(v, tuple) and len(v) == 4
               and all(isinstance(c, int) for c in v)]
    assert colours and all(c[3] == 255 for c in colours)
    assert normal.plot_legend_bg[3] != 255            # the palette had one


@pytest.fixture
def light(app, monkeypatch):
    """The shared window in light rendering, put back afterwards."""
    monkeypatch.setattr(app, "_save_render_mode", lambda: None)
    app._on_light_rendering_toggle(None, True)
    app.run_frame()
    yield app
    app._on_light_rendering_toggle(None, False)
    app.run_frame()


def test_the_test_window_starts_in_normal_rendering(app):
    """conftest pins the mode, so the suite draws the same on every machine
    even though Xvfb is itself a software renderer."""
    assert app._render_mode_pending is False
    assert app._light_rendering is False
    assert dpg.get_item_theme("main_window") in (0, None)
    assert PERF_GUI.render.startswith("normal")


def test_toggle_switches_everything_and_back(light):
    app = light
    assert app._light_rendering and app.theme.light_rendering
    assert dpg.get_value(app._light_rendering_chk) is True
    assert dpg.get_item_theme("main_window") == app.theme.flat_window_theme
    assert PERF_GUI.render.startswith("light")

    app._on_light_rendering_toggle(None, False)
    app.run_frame()
    assert not app._light_rendering and not app.theme.light_rendering
    assert dpg.get_item_theme("main_window") in (0, None)
    assert PERF_GUI.render.startswith("normal")


def test_theme_switch_keeps_the_mode(light):
    """The main window's fill is a palette colour: a light/dark switch has to
    rebind it for the new palette, and stay in light rendering."""
    app = light
    try:
        dpg.set_value(app._theme_radio, "Dark")
        app._on_theme_change()
        assert app.theme.palette.name == "dark"
        assert dpg.get_item_theme("main_window") == app.theme.flat_window_theme
    finally:
        dpg.set_value(app._theme_radio, "Light")
        app._on_theme_change()
    assert dpg.get_item_theme("main_window") == app.theme.flat_window_theme


def test_collapsed_panel_is_not_updated_in_light_rendering(light):
    app = light
    panel = "panel_cut_edges"      # a plain window, not a visual card
    dpg.configure_item(panel, show=True)
    try:
        for _ in range(3):
            app.run_frame()
        assert app._panel_live(panel)
        dpg.configure_item(panel, collapsed=True)
        for _ in range(3):
            app.run_frame()
        assert not app._panel_live(panel)
        # Normal rendering keeps updating it, as it always did.
        app._light_rendering = False
        assert app._panel_live(panel)
        app._light_rendering = True
        dpg.configure_item(panel, collapsed=False)
        for _ in range(3):
            app.run_frame()
        assert app._panel_live(panel)
    finally:
        dpg.configure_item(panel, collapsed=False, show=False)
    assert not app._panel_live(panel)
