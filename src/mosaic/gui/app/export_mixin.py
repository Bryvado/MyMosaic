"""CSV/metric export and map image save (PNG/PDF workers)."""
from mosaic import basemap as B
from mosaic.gui.layout import blend_fill
from mosaic.gui.map_style import KINDS, default_colors
from mosaic.gui.map_view import county_split_masks
from mosaic.scoring.opportunity import config_targets

from ._common import (
    _ASSETS_DIR,
    _MAP_DW,
    _PDF_PRECINCT_OFF_ALPHA,
    MapView,
    Optional,
    Path,
    dpg,
    log,
    np,
    output_dir,
    threading,
)

# Exports always render on white with dark text, regardless of the app theme.
_EXPORT_BG = (255, 255, 255, 255)
_EXPORT_FG = (28, 30, 34, 255)
# Splits view dims un-split counties; on the white page they recede to light grey.
_EXPORT_SPLITS_DIM = (230, 232, 236, 255)
_EXPORT_SPLITS_LIGHT = (244, 245, 247, 255)


# Points of PDF stroke per pixel of Map style width. The defaults (2.5, 1.5,
# 0.5px) come out at 0.75, 0.45 and 0.15pt, which is what the PDF drew before
# widths were adjustable.
_PT_PER_PX = 0.3


def _export_line_colors() -> dict:
    from mosaic.gui.theme import PALETTES
    return default_colors(PALETTES["light"])


def export_line_scale(scale: float) -> float:
    """How much an export at ``scale`` times screen size widens every line.

    Half-rate: doubling the size grows lines by half, not double, so a large
    export does not over-emphasize its borders. Continuous, not rounded:
    rounding put 3x and 4x on the same multiplier, so a 4x export's lines
    were lighter for their size than a 3x one's.
    """
    return max(1.0, 1.0 + 0.5 * (float(scale) - 1.0))


class ExportMixin:
    """CSV/metric export and map image save (PNG/PDF workers)."""

    def _on_export(self):
        if self._ensemble_active:
            return
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir() / f"assignments_{timestamp}.csv"
        self._do_export_to_path(output_path)

    def _do_export_to_path(self, output_path: Path, assignment=None) -> None:
        """Export labeled assignment CSV to a specific path: the plan on
        screen, or ``assignment`` (the best compliant plan) when given."""
        with self.state._lock:
            current = (self.state.current_assignment.copy()
                       if self.state.current_assignment is not None else None)
        on_screen = assignment is None
        if not on_screen:
            current = np.asarray(assignment).copy()
        if self.runner is None or current is None:
            return
        from mosaic.io import save_assignments
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        precinct_ids = None
        id_col_name = "precinct_id"
        if self.runner.gdf is not None and self._loaded_config is not None:
            col = self._loaded_config.id_col
            if col and col in self.runner.gdf.columns:
                precinct_ids = self.runner.gdf[col].tolist()
                id_col_name = col

        try:
            save_assignments(
                self._export_labeled_assignment(current),
                output_path,
                precinct_ids=precinct_ids,
                id_col_name=id_col_name,
                trend=self._trend_now(),
            )
        except Exception as exc:
            self.state.update(status_message=f"Export failed: {exc}")
            return
        side = self._write_county_rule_sidecar(current, output_path)
        self.state.update(
            status_message=f"Assignments saved to {output_path}"
            + (f" (county rule table: {side.name})" if side else ""))
        if on_screen:
            self._saved_plan = current.copy()   # mark the plan clean for the unsaved-changes guard
        # The history lists what each run produced; the snapshot was taken
        # when that run started, so the file is noted against it now.
        self._record_assignment_csv(output_path)

    def _write_county_rule_sidecar(self, assignment, output_path: Path):
        """Beside an assignments CSV, the County Rule view's per-county table
        (``<name>.county_rule.csv``), when the plan is being checked against
        the rule: the option or the County rule layer is on. A header row and
        nothing else means the plan meets the rule. None when not written."""
        try:
            on = (bool(dpg.get_value(self._rule_enabled))
                  or bool(dpg.get_value(self._rule_overlay)))
        except Exception:
            on = False
        if not on:
            return None
        rows = self.rule_table_rows(assignment)
        if rows is None:
            return None
        import csv
        path = output_path.with_name(output_path.stem + ".county_rule.csv")
        cols = ["county", "population", "r", "class", "entitled_or_n",
                "inside", "touching", "crossing", "violations", "pieces"]
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        except OSError as exc:
            log.warning("County rule table not written: %s", exc)
            return None
        return path

    def _on_export_metrics(self):
        if self._ensemble_active:
            return
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir() / f"metrics_{timestamp}.csv"
        self._do_export_metrics_to_path(output_path)

    def _do_export_metrics_to_path(self, output_path: Path) -> None:
        """Export per-district metrics CSV to a specific path."""
        with self.state._lock:
            current = (self.state.current_assignment.copy()
                       if self.state.current_assignment is not None else None)
        if self.runner is None or current is None:
            return
        from mosaic.io import save_metrics
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        n_dist = self.state.num_districts
        ideal_pop = (float(self.runner.populations.sum()) / n_dist
                     if n_dist > 0 else 1.0)
        dem, gop = self.runner.primary_election()
        cfg = self.state.score_config

        try:
            save_metrics(
                self._export_labeled_assignment(current),
                output_path,
                populations=self.runner.populations,
                ideal_pop=ideal_pop,
                dem_votes=dem,
                gop_votes=gop,
                pp_data=self.runner.pp_data,
                perimeter_units_to_km=getattr(
                    getattr(self.runner, "perimeter_data", None), "units_to_km", None),
                reock_data=self.runner.reock_data,
                county_ids=self.runner.county_array,
                win_prob_at_55=cfg.election_win_prob_at_55,
                swing_sigma=cfg.election_swing_sigma,
                vap_data=self.runner.vap_data,
                race_groups=self.state.race_groups_provided,
                opportunity_midpoint=cfg.opportunity_midpoint,
                opportunity_steepness=cfg.opportunity_steepness,
                opportunity_solid=cfg.opportunity_solid,
                opportunity_targets=config_targets(cfg),
                trend=self._trend_now(),
            )
        except Exception as exc:
            self.state.update(status_message=f"Metrics export failed: {exc}")
            return
        self.state.update(status_message=f"Metrics saved to {output_path}")

    # ── File menu: New / recent files / named saves ───────────────────────────

    def _on_file_save_assignments(self) -> None:
        """Save assignments with a native dialog on Windows or an automatic
        timestamped path in ``output/`` on other platforms."""
        if self.state.best_assignment is None:
            return
        import os
        from datetime import datetime
        default_name = f"assignments_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if os.name == "nt":
            path = self._native_save_csv(default_name)
            if not path:
                return
            out = Path(path)
            if out.suffix.lower() != ".csv":
                out = out.with_suffix(".csv")
            self._do_export_to_path(out)
        else:
            # No native save dialog off Windows (tkinter/DPG run-loop conflict);
            # fall back to an auto-named file in output/.
            self._do_export_to_path(output_dir() / f"{default_name}.csv")

    def _native_save_csv(self, default_name: str) -> str:
        """Windows native Save-As for a CSV, opened to output/. Returns the
        chosen path, or "" on cancel."""
        from mosaic.gui.file_dialog import windows_file_dialog
        out_dir = output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            return windows_file_dialog(
                save=True, title="Save CSV", file_filter="CSV (*.csv)|*.csv",
                initial_dir=out_dir, default_name=default_name, extension="csv",
            )
        except Exception:
            log.exception("CSV save picker failed")
            self.state.update(status_message="Could not open save picker. See log.")
            return ""

    def _on_file_save_metrics(self) -> None:
        """Save district metrics with a native dialog on Windows or an automatic
        timestamped path in ``output/`` on other platforms."""
        if self.state.best_assignment is None:
            return
        import os
        from datetime import datetime
        default_name = f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if os.name == "nt":
            path = self._native_save_csv(default_name)
            if not path:
                return
            out = Path(path)
            if out.suffix.lower() != ".csv":
                out = out.with_suffix(".csv")
            self._do_export_metrics_to_path(out)
        else:
            # No native save dialog off Windows (tkinter/DPG run-loop conflict);
            # fall back to an auto-named file in output/.
            self._do_export_metrics_to_path(output_dir() / f"{default_name}.csv")

    def _render_map_at_scale(self, scale: float) -> Optional[np.ndarray]:
        """Re-rasterize the current map at `scale`x resolution, cropped to the
        state's aspect ratio, and return rgba.

        Long edge is `_MAP_DW * scale` regardless of orientation; short edge is
        derived from the gdf's bounding-box aspect. Falls back to LANCZOS
        upscale of the cached frame if the runner/gdf isn't available.
        """
        src = self.map_view
        if src is None or not src._loaded:
            return None

        if (self.runner is None or self.runner.gdf is None
                or self.state.current_assignment is None):
            if src._last_rgba is None:
                return None
            if scale == 1.0:
                return src._last_rgba.copy()
            from PIL import Image
            img = Image.fromarray(src._last_rgba, mode="RGBA")
            new_size = (int(img.width * scale), int(img.height * scale))
            return np.asarray(
                img.resize(new_size, Image.LANCZOS), dtype=np.uint8,
            )

        bounds = self.runner.gdf.total_bounds
        gw = max(float(bounds[2] - bounds[0]), 1e-9)
        gh = max(float(bounds[3] - bounds[1]), 1e-9)
        long_edge = max(1, int(_MAP_DW * scale))
        if gw >= gh:
            w = long_edge
            h = max(1, int(round(long_edge * gh / gw)))
        else:
            h = long_edge
            w = max(1, int(round(long_edge * gw / gh)))
        offscreen = MapView(texture_tag="__offscreen", draw_w=w, draw_h=h)
        offscreen._bg_color = np.array(_EXPORT_BG, dtype=np.uint8)
        offscreen._splits_dim = np.array(_EXPORT_SPLITS_DIM, dtype=np.uint8)
        offscreen._splits_light = np.array(_EXPORT_SPLITS_LIGHT, dtype=np.uint8)
        for flag in ("county_overlay", "partisan_overlay",
                     "district_partisan_overlay", "splits_view",
                     "compactness_view", "pop_dev_view", "demographic_overlay",
                     "precinct_demographic_overlay",
                     "show_labels", "precinct_overlay", "show_district_lines",
                     # The export fades its fill exactly as the screen does,
                     # toward the white page instead of the screen background.
                     "fill_opacity"):
            setattr(offscreen, flag, getattr(src, flag))
        offscreen.fast_labels = False  # precise label placement for export
        offscreen.line_scale = export_line_scale(scale)
        # Map style travels with the export. A line the user has not coloured
        # takes the light theme's default, since the page is white whatever
        # the screen's theme is.
        offscreen.style = src.style
        offscreen.line_colors = _export_line_colors()

        # The export shows what the screen shows: the same election, or the
        # same projection, as the Older / Newer / Projected selector.
        dem, gop, offscreen.partisan_trend = self._map_partisan_source()
        offscreen.load(
            self.runner.gdf,
            county_array=self.runner.county_array,
            dem_votes=dem, gop_votes=gop,
            pp_data=self.runner.pp_data,
            reock_data=self.runner.reock_data,
            populations=self.runner.populations,
            vap_data=self.runner.vap_data,
        )

        with self.state._lock:
            assignment = self.state.current_assignment.copy()
            initial = (self.state.initial_assignment.copy()
                       if self.state.initial_assignment is not None else None)
            n_dist = self.state.num_districts
        # The basemap is painted again for this raster: the export covers the
        # whole map at its own size, not the view on screen.
        with_basemap = src.basemap_on and self._export_basemap(offscreen)
        rgba = offscreen.compose_rgba(assignment, n_dist, initial)
        if rgba is not None and with_basemap:
            from mosaic.gui.theme import PALETTES
            B.stamp_attribution(
                rgba, self._basemap_colors(PALETTES["light"]), scale)
        return rgba

    def _on_save_map(self):
        if self._ensemble_active:
            return
        if getattr(self, "_saving", False):
            return
        if self.map_view is None or not self.map_view._loaded:
            self.state.update(status_message="Nothing to save: load a shapefile first.")
            return
        self._saving = True
        dpg.configure_item(self._save_spinner, show=True)
        self.state.update(status_message="Saving map...")

        def _worker():
            from datetime import datetime

            from PIL import Image
            try:
                rgba = self._render_map_at_scale(1.0)
                if rgba is None:
                    self.state.update(
                        status_message="Save failed: map not ready.",
                    )
                    return
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = output_dir() / f"map_{timestamp}.png"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgba, mode="RGBA").save(output_path)
                self.state.update(status_message=f"Map saved to {output_path}")
            except Exception as exc:
                self.state.update(status_message=f"Save failed: {exc}")
            finally:
                dpg.configure_item(self._save_spinner, show=False)
                self._saving = False
        threading.Thread(target=_worker, daemon=True).start()

    def _on_advanced_save_open(self):
        if self.map_view is None or self.map_view._last_rgba is None:
            self.state.update(status_message="Nothing to save: load a shapefile first.")
            return
        dpg.configure_item("popup_adv_save", show=True)

    def _on_adv_fmt_changed(self):
        """Show Raster DPI row only when PNG is selected."""
        is_pdf = "PDF" in dpg.get_value(self._adv_save_fmt)
        dpg.configure_item(self._adv_dpi_group, show=not is_pdf)

    def _adv_save_ready(self) -> bool:
        return (self.map_view is not None
                and self.map_view._loaded
                and self.state.current_assignment is not None)

    def _adv_begin(self, status: str) -> None:
        self._saving = True
        for btn in (self._adv_save_btn, self._adv_save_as_btn,
                    self._adv_close_btn):
            dpg.configure_item(btn, enabled=False)
        dpg.configure_item(self._adv_save_spinner, show=True)
        dpg.set_value(self._adv_save_status, status)
        dpg.configure_item(self._adv_save_status, show=True)

    def _adv_finish(self, close: bool = True) -> None:
        dpg.configure_item(self._adv_save_spinner, show=False)
        dpg.configure_item(self._adv_save_status, show=False)
        for btn in (self._adv_save_btn, self._adv_save_as_btn,
                    self._adv_close_btn):
            dpg.configure_item(btn, enabled=True)
        if close:
            dpg.configure_item("popup_adv_save", show=False)
        self._saving = False

    def _adv_get_dpi(self) -> int:
        if not hasattr(self, "_adv_save_dpi") or self._adv_save_dpi is None:
            return 192
        return int(dpg.get_value(self._adv_save_dpi).split()[0])

    def _adv_dispatch(self, output_path) -> None:
        """Start the PNG or PDF worker for the current format selection."""
        fmt_str = dpg.get_value(self._adv_save_fmt) if self._adv_save_fmt else ""
        is_pdf = "PDF" in fmt_str
        title = dpg.get_value(self._adv_save_title).strip()
        dpi = self._adv_get_dpi()
        if is_pdf:
            threading.Thread(
                target=self._pdf_vector_worker,
                args=(title, output_path),
                daemon=True,
            ).start()
        else:
            threading.Thread(
                target=self._png_worker,
                args=(title, dpi, output_path),
                daemon=True,
            ).start()

    def _on_advanced_save_confirm(self):
        """Save to an auto-timestamped path."""
        if getattr(self, "_saving", False):
            return
        if not self._adv_save_ready():
            self.state.update(status_message="Nothing to save: load a shapefile first.")
            dpg.configure_item("popup_adv_save", show=False)
            return
        fmt_str = dpg.get_value(self._adv_save_fmt) if self._adv_save_fmt else ""
        is_pdf = "PDF" in fmt_str
        dpi = self._adv_get_dpi()
        self._adv_begin("Rendering PDF..." if is_pdf else f"Rendering {dpi} DPI...")
        self._adv_dispatch(output_path=None)

    def _on_advanced_save_as(self):
        """Save to a chosen path (Windows native dialog); auto-name elsewhere."""
        if getattr(self, "_saving", False):
            return
        if not self._adv_save_ready():
            self.state.update(status_message="Nothing to save: load a shapefile first.")
            return
        fmt_str = dpg.get_value(self._adv_save_fmt) if self._adv_save_fmt else ""
        is_pdf = "PDF" in fmt_str
        import os
        if os.name != "nt":
            # No native save dialog off Windows: PowerShell is Windows-only, and a
            # tkinter dialog would risk the mac/DPG run-loop conflict the Open
            # picker already avoids. Fall back to an auto-named file in output/.
            dpi = self._adv_get_dpi()
            self._adv_begin("Rendering PDF..." if is_pdf else f"Rendering {dpi} DPI...")
            self._adv_dispatch(output_path=None)
            return
        self._adv_begin("Waiting for save dialog...")

        def _ask():
            from datetime import datetime as _dt

            from mosaic.gui.file_dialog import windows_file_dialog
            ext = "pdf" if is_pdf else "png"
            filt = "PDF Document|*.pdf" if is_pdf else "PNG Image|*.png"
            default_name = f"map_{_dt.now().strftime('%Y%m%d_%H%M%S')}"
            out_dir = output_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                path = windows_file_dialog(
                    save=True, title="Save Map", file_filter=filt,
                    initial_dir=out_dir, default_name=default_name, extension=ext,
                )
            except Exception:
                log.exception("Map save picker failed")
                self.state.update(status_message="Could not open save picker. See log.")
                self._adv_finish(close=False)
                return
            if not path:
                self._adv_finish(close=False)
                return
            dpi = self._adv_get_dpi()
            dpg.set_value(self._adv_save_status,
                          "Rendering PDF..." if is_pdf
                          else f"Rendering {dpi} DPI...")
            self._adv_dispatch(output_path=Path(path))

        threading.Thread(target=_ask, daemon=True).start()

    # ── Save workers ─────────────────────────────────────────────────────────

    def _pdf_vector_worker(self, title: str, output_path) -> None:
        """Build a true vector PDF on US Letter paper (auto landscape/portrait).
        Precinct fills and all outlines are real vector paths, not a raster."""
        from copy import copy
        from datetime import datetime

        from mosaic.gui.export_geometry import (
            grouped_geometry,
            is_valid_coverage,
            line_paths,
            polygon_path,
            shared_boundary,
            union_geometry,
        )

        fig = None
        try:
            if self.runner is None or self.runner.gdf is None:
                self.state.update(
                    status_message="PDF save failed: no shapefile loaded.")
                return
            with self.state._lock:
                assignment = self.state.current_assignment.copy()
                initial = (self.state.initial_assignment.copy()
                           if self.state.initial_assignment is not None
                           else None)
                n_dist = self.state.num_districts

            gdf = self.runner.gdf
            mv = copy(self.map_view)  # freeze display flags during export
            n   = len(gdf)
            geometry = gdf.geometry.copy()
            coverage = is_valid_coverage(geometry.array)

            # ── Per-precinct fill colours (same logic as MapView LUTs) ────────
            if mv.partisan_overlay and mv._dem_votes is not None:
                lut = mv._build_partisan_lut()
                fill_rgba = lut[:n]
            elif mv.district_partisan_overlay and mv._dem_votes is not None:
                lut = mv._build_district_partisan_lut(assignment, n_dist)
                fill_rgba = lut[:n]
            elif mv.compactness_view and mv._pp_data is not None:
                lut = mv._build_compactness_lut(assignment, n_dist)
                fill_rgba = lut[:n]
            elif mv.pop_dev_view and mv._populations is not None:
                lut = mv._build_pop_dev_lut(assignment, n_dist)
                fill_rgba = lut[:n]
            elif mv.precinct_demographic_overlay and mv._vap is not None:
                lut = mv._build_precinct_demographic_lut()
                fill_rgba = lut[:n]
            elif mv.demographic_overlay and mv._vap is not None:
                lut = mv._build_demographic_lut(assignment, n_dist)
                fill_rgba = lut[:n]
            else:
                from mosaic.gui.map_view import DISTRICT_COLORS, stable_color_mapping
                nc = len(DISTRICT_COLORS)
                ci_arr = (stable_color_mapping(assignment, initial, n_dist)
                          if initial is not None and len(initial) == len(assignment)
                          else assignment)
                fill_rgba = np.zeros((n, 4), dtype=np.uint8)
                for i in range(n):
                    r, g, b = DISTRICT_COLORS[int(ci_arr[i]) % nc]
                    fill_rgba[i] = (r, g, b, 255)

            # Fill opacity. Without a basemap the fill fades toward the white
            # page, which needs no transparency in the PDF; over a basemap the
            # fill collection carries the alpha instead (set where it is added).
            opacity = min(1.0, max(0.0, float(mv.fill_opacity)))
            line_mpl = {kind: tuple(c / 255 for c in mv.style.color(
                kind, _export_line_colors())) for kind in KINDS}
            fill_mpl = (fill_rgba[:, :3] if mv.basemap_on else blend_fill(
                fill_rgba[:, :3], _EXPORT_BG, opacity)) / 255.0

            # ── Matplotlib setup ──────────────────────────────────────────────
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams['font.family'] = 'sans-serif'
            plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
            import matplotlib.patheffects as _pe
            from matplotlib.collections import PatchCollection
            from matplotlib.font_manager import FontProperties
            from matplotlib.patches import PathPatch

            bounds = geometry.total_bounds
            bx0, by0, bx1, by1 = (float(v) for v in bounds)
            gw = max(bx1 - bx0, 1e-9)
            gh = max(by1 - by0, 1e-9)
            map_ratio = gw / gh

            br, bg_c, bb, _ = _EXPORT_BG
            bg_mpl = (br / 255.0, bg_c / 255.0, bb / 255.0)

            # ── Page layout: US Letter, fixed-inch title/caption bands ────────
            # The map is fit as large as possible inside the printable area
            # (page minus PAGE_MARGIN) after reserving fixed-height bands, in
            # whichever orientation (portrait 8.5x11 / landscape 11x8.5) yields
            # the larger MAP. Bands are a fixed number of inches, so they never
            # scale with — and shrink — the map. The caption+map+title stack is
            # centered vertically; the map is centered horizontally.
            PAGE_MARGIN = 0.4                        # inches, printer safe area
            TITLE_BAND  = 0.5 if title else 0.0      # inches, fixed title band
            CAP_BAND    = 0.35                       # inches, fixed caption band

            def _fit_map(fw, fh):
                aw = fw - 2 * PAGE_MARGIN
                ah = fh - 2 * PAGE_MARGIN - TITLE_BAND - CAP_BAND
                if aw <= 0 or ah <= 0:
                    return 0.0, 0.0, 0.0
                if aw / ah >= map_ratio:
                    mh, mw = ah, ah * map_ratio
                else:
                    mw, mh = aw, aw / map_ratio
                return mw, mh, mw * mh

            _pw, _ph, p_area = _fit_map(8.5, 11.0)
            _lw, _lh, l_area = _fit_map(11.0, 8.5)
            if p_area >= l_area:
                fig_w, fig_h = 8.5, 11.0
                map_w, map_h = _pw, _ph
            else:
                fig_w, fig_h = 11.0, 8.5
                map_w, map_h = _lw, _lh

            map_left     = (fig_w - map_w) / 2.0
            stack_bottom = (PAGE_MARGIN
                            + ((fig_h - 2 * PAGE_MARGIN)
                               - (CAP_BAND + map_h + TITLE_BAND)) / 2.0)

            ax_l   = map_left / fig_w
            ax_b   = (stack_bottom + CAP_BAND) / fig_h
            ax_w   = map_w / fig_w
            ax_h_f = map_h / fig_h

            # Text anchors (figure fractions): caption at 90% width, centered in
            # the bottom band; title at 50% width, centered in the top band.
            cap_x   = (map_left + 0.90 * map_w) / fig_w
            cap_y   = (stack_bottom + 0.5 * CAP_BAND) / fig_h
            title_x = (map_left + 0.50 * map_w) / fig_w
            title_y = (stack_bottom + CAP_BAND + map_h + 0.5 * TITLE_BAND) / fig_h

            fig = plt.figure(figsize=(fig_w, fig_h))
            fig.patch.set_facecolor(bg_mpl)

            ax = fig.add_axes([ax_l, ax_b, ax_w, ax_h_f])
            ax.set_facecolor(bg_mpl)
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.set_xlim(bx0, bx1)
            ax.set_ylim(by0, by1)

            # ── Basemap: the one raster in an otherwise vector page ───────────
            # Painted for exactly the axes' extent, so it lines up with the
            # vector precincts drawn over it.
            pdf_basemap = None
            if mv.basemap_on:
                from mosaic.gui.theme import PALETTES
                px_w = 1800
                px_h = max(1, int(round(px_w * (by1 - by0) / max(bx1 - bx0, 1e-9))))
                # A Projection pads its bounds by 4%; undo that so the raster's
                # edges are the axes' edges.
                frame = B.Projection((bx0, by0, bx1, by1), px_w, px_h,
                                     (0.02, 0.02, 0.98, 0.98))
                try:
                    pdf_basemap = B.render(
                        self._basemap_store, self.runner.gdf.crs, frame,
                        self._basemap_colors(PALETTES["light"]))
                except Exception:
                    log.exception("PDF basemap failed")
                if pdf_basemap is not None and not pdf_basemap.drawn:
                    pdf_basemap = None
            if pdf_basemap is not None:
                left, bottom, right, top = frame.visible_bounds()
                ax.imshow(pdf_basemap.rgb, extent=(left, right, bottom, top),
                          zorder=0, interpolation="bilinear", aspect="auto")
                ax.set_xlim(bx0, bx1)
                ax.set_ylim(by0, by1)

            # ── Gentle geometry simplification to shrink the vector PDF ───────
            # Douglas-Peucker at a fraction of a print pixel (fitted map size at
            # 300 DPI), so the deviation stays sub-pixel and invisible on paper.
            # Per-precinct vertex count is the dominant size driver and the
            # precinct grid reuses these same paths, so simplifying here shrinks
            # both the fills and the grid. The district/county dissolve below
            # keeps unsimplified geometry (see note there). Raise _SIMPLIFY_PX to
            # shrink more aggressively (watch for hairline gaps between precincts).
            _SIMPLIFY_PX = 0.5
            _data_per_px = (gw / map_w) / 300.0 if map_w > 0 else 0.0
            _simp_tol = _data_per_px * _SIMPLIFY_PX
            geom_simplified = (geometry.simplify(_simp_tol)
                               if _simp_tol > 0 else geometry)

            # ── Precinct fills (batched PatchCollection) ──────────────────────
            patches, colors = [], []
            for i, geom in enumerate(geom_simplified):
                path = polygon_path(geom)
                if path is None:
                    continue
                patches.append(PathPatch(path))
                colors.append(fill_mpl[i])
            if patches:
                # Fills: no edges (keeps PDF edge transparency independent)
                fills = PatchCollection(patches, facecolors=colors,
                                        edgecolors='none')
                if pdf_basemap is not None and opacity < 1.0:
                    fills.set_alpha(opacity)
                ax.add_collection(fills, autolim=False)
                # Precinct boundaries: prominent when the Precincts overlay is on,
                # near-invisible when off. Stroke-only; set_alpha() writes a PDF /CA.
                # With the overlay on they take the Map style width and colour;
                # off, a near-invisible white hairline still closes the seams
                # between neighbouring fills.
                precinct_pt = mv.style.width("precinct") * _PT_PER_PX
                if mv.precinct_overlay and precinct_pt > 0:
                    edge_coll = PatchCollection(
                        patches, facecolors='none',
                        edgecolors=[line_mpl["precinct"]], linewidths=precinct_pt)
                else:
                    edge_coll = PatchCollection(patches, facecolors='none',
                                                edgecolors='white', linewidths=0.2)
                    edge_coll.set_alpha(_PDF_PRECINCT_OFF_ALPHA)
                ax.add_collection(edge_coll, autolim=False)

            # ── Pre-dissolve district & county geometries (fast, avoids
            #    looping n_dist × unary_union over all precincts) ───────────────
            # Dissolve from unsimplified geometry: independently simplified precincts
            # no longer share exact edges, so their union leaves interior slivers
            # that the district/county borders would trace as jagged lines.
            have_county = (mv._county_array is not None
                           and (mv.county_overlay or mv.splits_view))
            if have_county:
                cty_geoms, cty_paths = grouped_geometry(geometry, mv._county_array, coverage)
            dist_geoms, dist_paths = grouped_geometry(geometry, assignment, coverage)

            # ── Splits view: dim clean (un-split) counties ────────────────────
            if mv.splits_view and mv._county_array is not None:
                ca  = mv._county_array
                nct = int(ca.max()) + 1
                county_clean, county_contained = county_split_masks(assignment, ca, n_dist)
                dim_c = (_EXPORT_SPLITS_DIM[0] / 255, _EXPORT_SPLITS_DIM[1] / 255,
                         _EXPORT_SPLITS_DIM[2] / 255)
                dim_patches = []
                dim_colors = []
                for ci_idx in range(nct):
                    if ((county_clean[ci_idx] or county_contained[ci_idx])
                            and ci_idx in cty_geoms.index):
                        p = cty_paths[ci_idx]
                        if p:
                            dim_patches.append(PathPatch(p))
                            dim_colors.append(tuple(c / 255 for c in _EXPORT_SPLITS_LIGHT[:3])
                                              if county_contained[ci_idx] else dim_c)
                if dim_patches:
                    ax.add_collection(
                        PatchCollection(dim_patches,
                                        facecolors=dim_colors,
                                        edgecolors="none", linewidths=0),
                        autolim=False)

            # ── County borders ────────────────────────────────────────────────
            # Shown by Counties, or by Splits view, which is about them.
            place_pt = mv.style.width("place") * _PT_PER_PX
            show_places = have_county and (mv.county_overlay or mv.splits_view)
            if show_places and place_pt > 0:
                for p in cty_paths.values():
                    if p:
                        # Limits are fixed above. add_artist avoids rescanning
                        # every outline vertex for unused autoscale limits.
                        ax.add_artist(PathPatch(p, facecolor="none",
                                               edgecolor=line_mpl["place"],
                                               linewidth=place_pt))

            # ── District borders (dissolved geoms, no per-precinct loop) ──────
            district_pt = mv.style.width("district") * _PT_PER_PX
            for p in dist_paths.values():
                if p and mv.show_district_lines and district_pt > 0:
                    ax.add_artist(PathPatch(p, facecolor="none",
                                           edgecolor=line_mpl["district"],
                                           linewidth=district_pt))

            # ── County lines along district borders ───────────────────────────
            # As on screen: drawn again, narrower, down the middle of the
            # district border wherever the two coincide.
            if show_places and mv.show_district_lines and district_pt > 0:
                shared = shared_boundary(dist_geoms, cty_geoms)
                shared_pt = min(place_pt, 0.5 * district_pt)
                if shared is not None and shared_pt > 0:
                    for p in line_paths(shared):
                        ax.add_artist(PathPatch(p, facecolor="none",
                                               edgecolor=line_mpl["place"],
                                               linewidth=shared_pt))

            # ── State outline (union of already-dissolved district geoms) ──────
            outline_pt = mv.style.width("outline") * _PT_PER_PX
            state_geometry = geometry.array if coverage else dist_geoms.array
            p = (polygon_path(union_geometry(state_geometry, coverage))
                 if outline_pt > 0 else None)
            if p:
                ax.add_artist(PathPatch(p, facecolor="none",
                                       edgecolor=line_mpl["outline"],
                                       linewidth=outline_pt))

            # ── District labels ───────────────────────────────────────────────
            if mv.show_labels:
                from shapely.ops import polylabel as _polylabel

                from mosaic.gui.map_view import stable_color_mapping
                ci_arr = (stable_color_mapping(assignment, initial, n_dist)
                          if initial is not None and len(initial) == len(assignment)
                          else assignment)
                lm     = mv.district_label_map
                use_lm = lm is not None and len(lm) == n_dist
                font_path = _ASSETS_DIR / "fonts" / "inter" / "Inter-SemiBold.ttf"
                fp = (FontProperties(fname=str(font_path))
                      if font_path.exists() else None)
                # Cascade per label: BASE_PT if it fits, else shrink to the
                # district's inscribed circle, else drop it (below MIN_PT it is
                # too small to place without overlapping a neighbour). Never
                # grows past BASE_PT, which is the normal label size.
                BASE_PT, MIN_PT = 7.0, 3.5
                pts_per_data = 72.0 * map_w / gw if gw > 0 else 0.0
                # Pole of inaccessibility (deepest interior point) rather than
                # representative_point(), which can sit on a concave edge.
                _lbl_tol = max(gw, gh) / 1000.0
                for d in range(n_dist):
                    if d not in dist_geoms.index:
                        continue
                    mask = assignment == d
                    if not mask.any():
                        continue
                    si       = int(ci_arr[mask][0])
                    num      = int(lm[si]) if use_lm else si + 1
                    _dgeom = dist_geoms.loc[d]
                    if _dgeom.geom_type == "MultiPolygon":
                        _dgeom = max(_dgeom.geoms, key=lambda g: g.area)
                    try:
                        label_pt = _polylabel(_dgeom, tolerance=_lbl_tol)
                    except Exception:
                        label_pt = dist_geoms.loc[d].representative_point()
                    # Radius of the largest empty circle at the label point, in
                    # points on the page.
                    r_pt = label_pt.distance(_dgeom.boundary) * pts_per_data
                    # Largest size whose digits fit inside that circle (diagonal
                    # fit, ~0.9 fill), capped at BASE_PT; drop if it can't reach
                    # MIN_PT.
                    if r_pt > 0.0:
                        fit = 0.9 * r_pt / np.hypot(0.275 * len(str(num)), 0.36)
                        if fit < MIN_PT:
                            continue
                        size = min(BASE_PT, fit)
                    else:
                        size = BASE_PT
                    kw = dict(ha="center", va="center", fontsize=size,
                              color="white",
                              path_effects=[_pe.withStroke(
                                  linewidth=1.75 * size / BASE_PT,
                                  foreground="black")])
                    if fp:
                        ax.text(label_pt.x, label_pt.y, str(num),
                                fontproperties=fp, **kw)
                    else:
                        ax.text(label_pt.x, label_pt.y, str(num),
                                fontweight="bold", **kw)

            # ── Title (50% width, centered in the top band) ───────────────────
            if title:
                body_r, body_g, body_b, _ = _EXPORT_FG
                fig.text(title_x, title_y, title,
                         ha="center", va="center",
                         fontsize=14, fontweight="bold",
                         color=(body_r / 255, body_g / 255, body_b / 255))

            # ── Basemap place names, above the lines like on screen ───────────
            if pdf_basemap is not None and pdf_basemap.labels is not None:
                left, bottom, right, top = frame.visible_bounds()
                ax.imshow(pdf_basemap.labels, extent=(left, right, bottom, top),
                          zorder=6, interpolation="bilinear", aspect="auto")
                ax.set_xlim(bx0, bx1)
                ax.set_ylim(by0, by1)

            # ── Caption (80% width, centered in the bottom band) ──────────────
            cap_r, cap_g, cap_b, _ = _EXPORT_FG
            fig.text(cap_x, cap_y,
                     "Made with Mosaic" if pdf_basemap is None
                     else f"Made with Mosaic.  {B.ATTRIBUTION}",
                     ha="center", va="center", fontsize=7,
                     color=(cap_r / 255, cap_g / 255, cap_b / 255))

            # ── Write file ────────────────────────────────────────────────────
            if output_path is None:
                timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = output_dir() / f"map_{timestamp}.pdf"
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(output_path), format="pdf")
            plt.close(fig)
            fig = None
            self.state.update(status_message=f"Map saved to {output_path}")
            self._open_in_os(output_path)

        except Exception as exc:
            self.state.update(status_message=f"PDF export failed: {exc}")
        finally:
            if fig is not None:
                plt.close(fig)
            self._adv_finish()

    def _png_worker(self, title: str, dpi: int, output_path) -> None:
        """Rasterise the map at the given DPI and save as PNG."""
        from datetime import datetime

        from PIL import Image, ImageDraw, ImageFont
        scale = dpi / 96.0
        try:
            rgba = self._render_map_at_scale(scale)
            if rgba is None:
                self.state.update(status_message="Save failed: map not ready.")
                return

            img = Image.fromarray(rgba, mode="RGBA")
            font_path = _ASSETS_DIR / "fonts" / "inter" / "Inter-SemiBold.ttf"

            br, bg, bb, _ = _EXPORT_BG

            cap_size       = max(10, int(11 * scale))
            cap_margin     = max(8,  int(12 * scale))
            bottom_strip_h = cap_size + 2 * cap_margin
            try:
                cap_font = ImageFont.truetype(str(font_path), cap_size)
            except OSError:
                cap_font = ImageFont.load_default()

            top_strip_h = 0
            title_font  = None
            if title:
                r, g, b, _ = _EXPORT_FG
                top_strip_h = max(28, int(36 * scale))
                font_size   = max(14, int(18 * scale))
                try:
                    title_font = ImageFont.truetype(str(font_path), font_size)
                except OSError:
                    title_font = ImageFont.load_default()

            new_img = Image.new(
                "RGBA",
                (img.width, img.height + top_strip_h + bottom_strip_h),
                (br, bg, bb, 255),
            )
            new_img.paste(img, (0, top_strip_h), img)
            draw = ImageDraw.Draw(new_img)
            if title:
                draw.text(
                    (img.width // 2, top_strip_h // 2), title,
                    fill=(r, g, b, 255), font=title_font, anchor="mm",
                )
            cap_r, cap_g, cap_b, _ = _EXPORT_FG
            draw.text(
                (new_img.width - cap_margin, new_img.height - cap_margin),
                "Made with Mosaic",
                fill=(cap_r, cap_g, cap_b, 255),
                font=cap_font, anchor="rs",
            )

            if output_path is None:
                timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = output_dir() / f"map_{timestamp}.png"
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            new_img.save(output_path, dpi=(dpi, dpi))
            self.state.update(status_message=f"Map saved to {output_path}")
            self._open_in_os(output_path)
        except Exception as exc:
            self.state.update(status_message=f"PNG export failed: {exc}")
        finally:
            self._adv_finish()
