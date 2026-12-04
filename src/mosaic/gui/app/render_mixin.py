"""Light rendering: the interface drawn cheaply for a software renderer."""
import json
from contextlib import contextmanager

from mosaic.gui import render_mode as R
from mosaic.perf import GUI as PERF_GUI

from ._common import _SETTINGS_DIR, dpg, log

_RENDER_FILE = _SETTINGS_DIR / "render.json"


class RenderMixin:
    """Detects a software renderer and switches light rendering on and off.

    With no GPU every pixel is painted on the CPU, so a frame costs what its
    painted area costs, counted once per layer: the window's background, then
    each column's background over it, then the scroll areas inside those.
    Light rendering paints fewer layers:

    * the columns of the main window paint no background of their own; the
      window is filled once in their colour instead;
    * no dimming layer behind a modal dialog or a focused workflow;
    * square corners, no anti-aliased lines or fills, no translucent colours;
    * a chart in a collapsed window is not fed new points.

    Normal rendering is what it was before this existed: nothing here runs
    differently unless the mode is on.
    """

    def _init_render_mode(self):
        self._light_rendering = False
        self._render_mode_pending = True     # decided on the first frame
        self._render_saved = None            # the Appearance toggle, if used
        self._render_reason = ""
        self._gl_renderer = ""
        self._light_rendering_chk = 0

    # ── The saved choice (.mosaic/render.json) ───────────────────────────────

    def _load_render_mode(self) -> None:
        try:
            data = json.loads(_RENDER_FILE.read_text(encoding="utf-8"))
        except Exception:
            return                      # missing or unreadable: detect instead
        value = data.get("light_rendering") if isinstance(data, dict) else None
        if isinstance(value, bool):
            self._render_saved = value

    def _save_render_mode(self) -> None:
        try:
            _SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
            _RENDER_FILE.write_text(
                json.dumps({"light_rendering": self._light_rendering}),
                encoding="utf-8")
        except Exception:
            pass

    # ── Detection, on the first frame ────────────────────────────────────────

    def _detect_render_mode(self) -> None:
        """Read the renderer and pick the mode. The OpenGL context exists
        only once the viewport is shown, so this cannot run from setup()."""
        self._render_mode_pending = False
        self._gl_renderer = R.gl_renderer()
        light, self._render_reason = R.decide(
            self._gl_renderer, R.env_override(), self._render_saved)
        self._set_light_rendering(light)

    def _set_light_rendering(self, light: bool) -> None:
        self._light_rendering = bool(light)
        self._apply_render_mode()
        if self._light_rendering_chk:
            dpg.set_value(self._light_rendering_chk, self._light_rendering)
        mode = "light" if self._light_rendering else "normal"
        # Carried into a run's perf sidecar, so two logs can be told apart.
        PERF_GUI.render = f"{mode}; {self._gl_renderer or 'renderer unknown'}"
        log.info("Rendering mode: %s (%s; GL renderer: %s)", mode,
                 self._render_reason, self._gl_renderer or "not reported")

    def _on_light_rendering_toggle(self, _sender=None, value=None) -> None:
        self._render_reason = "Appearance setting"
        self._set_light_rendering(bool(value))
        self._save_render_mode()

    # ── Applying it ──────────────────────────────────────────────────────────

    def _apply_render_mode(self) -> None:
        """Bind what the current mode and palette call for. Also run after a
        light/dark switch, since the main window's fill is a palette colour."""
        light = self._light_rendering
        self.theme.light_rendering = light
        self.theme.apply(self.theme.palette.name)
        dpg.configure_app(anti_aliased_lines=not light,
                          anti_aliased_lines_use_tex=not light,
                          anti_aliased_fill=not light)
        dpg.bind_item_theme("main_window",
                            self.theme.flat_window_theme if light else 0)
        # The workflow backdrop takes its colour when it is built; drop it so
        # the next frame that needs one builds it for this mode.
        if dpg.does_item_exist("workflow_backdrop"):
            dpg.delete_item("workflow_backdrop")
            dpg.delete_item(self._workflow_backdrop_theme)

    # ── What a frame may skip ────────────────────────────────────────────────

    @contextmanager
    def _guard(self, name: str):
        """Run one per-frame chart or panel updater so that it cannot take
        the app down.

        An exception is logged once per updater, with its traceback in the
        crash log folder, and the rest of that updater is skipped for the
        frame. Later failures of the same updater are only counted. The
        frame, the other updaters and the run thread all carry on. Interface
        thread only: the search has its own handling, and an error there
        must end the run rather than be skipped.
        """
        try:
            yield
        except Exception as exc:
            if self._updater_strict:
                raise
            self._updater_failed(name, exc)

    def _updater_failed(self, name: str, exc: Exception) -> None:
        seen = self._updater_errors.get(name, 0)
        self._updater_errors[name] = seen + 1
        if seen:
            return
        try:
            from mosaic.crash import write_crash_log
            path = write_crash_log(exc, context={
                "phase": "interface updater",
                "updater": name,
                "iteration": self.state.current_iteration,
                "note": "the run was not stopped; this view is skipped "
                        "while it fails",
            })
            log.error("The %s view failed to update (%s: %s). It is skipped "
                      "while it fails; the run continues. Log: %s",
                      name, type(exc).__name__, exc, path, exc_info=exc)
        except Exception:
            # Reporting a failure must not become one.
            log.debug("could not report a failed updater", exc_info=True)

    def _panel_live(self, tag: str) -> bool:
        """Should this window's charts and tables be updated this frame?

        A closed window never was. In light rendering a collapsed one is not
        either: its contents are not drawn, and the series are rebuilt whole
        from the history buffers once it is open again.

        Dear PyGui does not record a collapse the user makes in the window's
        configuration; what it does report is whether the window's body was
        drawn last frame, which is False while collapsed. A window shown this
        frame reads False too, so its first update comes one frame later.
        """
        if not dpg.is_item_shown(tag):
            return False
        if not self._light_rendering:
            return True
        return dpg.is_item_visible(tag)
