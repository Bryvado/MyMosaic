"""County layers: the Excess splits and County rule checkboxes, the Excess
Splits view, zooming the map to a county, and picking a district.

The counts live in ``mosaic.excess_splits``; the drawing in MapView. This is
the half that knows the widgets. The layers and both views (this one and
County Rule) read one CountyTally, advanced to the plan on screen when the
map refreshes or a view does, never by the run.
"""
from __future__ import annotations

import numpy as np
import shapely

from mosaic.excess_splits import CountyTally
from mosaic.gui.state import AlgorithmStatus

from ._common import _LEFT_W, dpg

# (header, pixel width, row key)
_EXCESS_COLS = [
    ("County",      150, "name"),
    ("Population",   95, "population"),
    ("Allowed",      70, "allowed"),
    ("Touching",     75, "touching"),
    ("Excess",       65, "excess"),
]
# How much room to leave around a county the map zooms to.
_ZOOM_MARGIN = 1.3


class ExcessSplitsMixin:
    """The overlay toggle, the view, and zooming the map to a county."""

    # ── Construction ──────────────────────────────────────────────────────────

    def _init_excess_state(self) -> None:
        self._excess_tally = None
        self._excess_view_iter = -1       # iteration the view last showed
        self._excess_view_sig = None
        self._excess_bounds = None        # (id(gdf), per-county bounds)

    def _build_excess_overlay_toggle(self) -> None:
        """The two toolbar checkboxes; built inside the overlay row."""
        self._excess_overlay = dpg.add_checkbox(
            label="Excess splits", default_value=False, show=False,
            callback=self._on_excess_overlay_toggle)
        self._tooltip(
            self._excess_overlay,
            "Outline each county that touches more districts than its "
            "population needs (Classic Splitting's count). Light, medium and "
            "deep red for 1, 2 and 3 or more extra districts.")
        self._rule_overlay = dpg.add_checkbox(
            label="County rule", default_value=False, show=False,
            callback=self._on_rule_overlay_toggle)
        self._tooltip(
            self._rule_overlay,
            "Check the plan against the Texas House county rule, whether or "
            "not the run enforces it: counties with violations are outlined "
            "in red by count, and the pieces that would have to move are "
            "hatched. Works with any fill, and whether or not the run "
            "enforces the rule. Excess splits are not drawn while this "
            "layer is on.")

    def _build_excess_panel(self) -> None:
        width = sum(w for _, w, _ in _EXCESS_COLS) + 56   # columns + chrome
        with dpg.window(
            label="Excess Splits", tag="panel_excess_splits",
            show=False, width=width, height=380, pos=[_LEFT_W + 120, 110],
            on_close=lambda: dpg.set_value(self._panel_excess_item, False),
        ):
            self._excess_view_summary = self.theme.text(
                "Counties touching more districts than they need.", "muted",
                wrap=width - 24)
            dpg.add_spacer(height=4)
            with dpg.table(
                tag="excess_splits_table", header_row=True,
                borders_innerH=True, row_background=True,
                policy=dpg.mvTable_SizingFixedFit, scrollY=True,
                no_host_extendX=True, width=-1, height=-1,
            ):
                for label, w, _ in _EXCESS_COLS:
                    dpg.add_table_column(
                        label=label, width_fixed=True, init_width_or_weight=w,
                        no_resize=True, no_reorder=True)

    # ── The count ─────────────────────────────────────────────────────────────

    def _county_tally_for(self, assignment, n_districts):
        """The CountyTally advanced to ``assignment``, or None without
        counties. MapView calls this while composing a frame, so it runs on
        map refreshes (interface thread)."""
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return None
        if len(assignment) != len(r.county_array):
            return None
        tally = self._excess_tally
        if tally is None or not tally.matches(r.county_array, r.populations):
            tally = self._excess_tally = CountyTally(r.county_array, r.populations)
        return tally.update(assignment, n_districts,
                            self._rule_legal_variation())

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_excess_overlay_toggle(self, *_args) -> None:
        if self.map_view is None:
            return
        self.map_view.excess_source = self._county_tally_for
        self.map_view.excess_overlay = bool(dpg.get_value(self._excess_overlay))
        self._rerender_map()

    def _on_rule_overlay_toggle(self, *_args) -> None:
        if self.map_view is None:
            return
        self.map_view.excess_source = self._county_tally_for
        self.map_view.rule_overlay = bool(dpg.get_value(self._rule_overlay))
        if not self.map_view.rule_overlay:
            # A bar of the status window's histogram narrows the layer to its
            # counties until the layer is next switched off.
            self.map_view.rule_filter = None
        self._rerender_map()

    def _select_district(self, district) -> None:
        """Outline one district on the map; picking it again clears it."""
        if self.map_view is None:
            return
        same = self.map_view.selected_district == district
        self.map_view.selected_district = None if same else district
        self._rerender_map()

    def _on_panel_excess_toggle(self, *_args) -> None:
        dpg.configure_item("panel_excess_splits",
                           show=dpg.get_value(self._panel_excess_item))
        self._excess_view_iter = -1
        self._excess_view_sig = None

    def _sync_excess_available(self, has_county: bool) -> None:
        """Without a County column neither control is shown."""
        for chk, attr in ((self._excess_overlay, "excess_overlay"),
                          (self._rule_overlay, "rule_overlay")):
            dpg.configure_item(chk, show=has_county)
            if not has_county and dpg.get_value(chk):
                dpg.set_value(chk, False)
                if self.map_view is not None:
                    setattr(self.map_view, attr, False)
        if self.map_view is not None:
            self.map_view.selected_district = None
        dpg.configure_item(self._panel_excess_item, show=has_county)
        if not has_county and dpg.get_value(self._panel_excess_item):
            dpg.set_value(self._panel_excess_item, False)
            dpg.configure_item("panel_excess_splits", show=False)
        self._excess_tally = None
        self._excess_view_sig = None
        self._excess_view_iter = -1

    def _on_excess_row(self, sender, _app_data, county) -> None:
        dpg.set_value(sender, False)        # a row is a button, not a choice
        self._zoom_map_to_county(int(county))

    # ── Zoom ──────────────────────────────────────────────────────────────────

    def _county_bounds(self):
        """(C, 4) shapefile bounds of each county, worked out once per map."""
        r = self.runner
        gdf = r.gdf if r is not None else None
        if gdf is None or r.county_array is None:
            return None
        if self._excess_bounds is None or self._excess_bounds[0] != id(gdf):
            boxes = shapely.bounds(np.asarray(gdf.geometry.array))
            ca = np.asarray(r.county_array)
            n = int(ca.max()) + 1
            out = np.empty((n, 4))
            out[:, :2], out[:, 2:] = np.inf, -np.inf
            ok = np.isfinite(boxes).all(axis=1)
            for k in (0, 1):
                np.minimum.at(out[:, k], ca[ok], boxes[ok, k])
            for k in (2, 3):
                np.maximum.at(out[:, k], ca[ok], boxes[ok, k])
            self._excess_bounds = (id(gdf), out)
        return self._excess_bounds[1]

    def _zoom_map_to_county(self, county: int) -> bool:
        if not self._map_can_navigate():
            return False
        bounds = self._county_bounds()
        if bounds is None or not 0 <= county < len(bounds):
            return False
        if not np.isfinite(bounds[county]).all():
            return False
        frac = self.map_view.fit_fraction(bounds[county])
        if frac is None:
            return False
        x0, y0, x1, y1 = frac
        span = max(x1 - x0, y1 - y0) * _ZOOM_MARGIN
        span = min(1.0, max(1.0 / 32.0, span))
        changed = self._map_viewport._set((x0 + x1 - span) / 2,
                                          (y0 + y1 - span) / 2, span)
        if changed:
            # The same path a wheel zoom takes: the raster is rebuilt for
            # the new view once navigation settles.
            self._map_nav_revision += 1
            self._map_nav_changed_at = 0.0
            self._map_nav_failed_revision = None
            if self._map_native_input:
                self._set_map_axes()
            self._update_map_preview()
        return changed

    # ── Per frame ─────────────────────────────────────────────────────────────

    def _county_view_due(self, last_iter: int, sig, running: bool,
                         iteration: int) -> bool:
        """District Info's schedule: every N iterations (its slider) while
        running, whenever the plan changes otherwise."""
        if sig == last_iter[1]:
            return False
        if running and last_iter[0] >= 0:
            every = max(1, int(dpg.get_value(self._dist_info_update_every)))
            if iteration - last_iter[0] < every:
                return False
        return True

    def _update_excess_view(self) -> None:
        if not self._panel_live("panel_excess_splits"):
            return
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return
        with self.state._lock:
            assignment = self.state.current_assignment
            iteration = self.state.current_iteration
            n_districts = self.state.num_districts
            status = self.state.status
        if assignment is None or len(assignment) != len(r.county_array):
            return
        running = status in (AlgorithmStatus.RUNNING,
                             AlgorithmStatus.PARTITIONING)
        sig = (id(assignment), iteration, n_districts)
        if not self._county_view_due((self._excess_view_iter, self._excess_view_sig),
                                     sig, running, iteration):
            return
        self._excess_view_sig = sig
        self._excess_view_iter = iteration

        tally = self._county_tally_for(assignment, n_districts)
        if tally is None:
            return
        excess = tally.excess
        rows = tally.excess_rows()
        names = r.county_names or []
        total = int(excess.sum())
        dpg.set_value(
            self._excess_view_summary,
            f"Total excess {total} in {len(rows)} "
            f"{'county' if len(rows) == 1 else 'counties'} (current plan). "
            "Click a row to zoom the map to it."
            if rows else
            "Total excess 0: every county touches no more districts than "
            "its population needs.")
        dpg.delete_item("excess_splits_table", children_only=True, slot=1)
        for row in rows:
            c = row["county"]
            cells = {
                "name": names[c] if c < len(names) else str(c),
                "population": f"{row['population']:,.0f}",
                "allowed": str(row["allowed"]),
                "touching": str(row["touching"]),
                "excess": str(row["excess"]),
            }
            with dpg.table_row(parent="excess_splits_table"):
                for i, (_, _, key) in enumerate(_EXCESS_COLS):
                    if i == 0:
                        dpg.add_selectable(
                            label=cells[key], span_columns=True,
                            user_data=c, callback=self._on_excess_row)
                    else:
                        dpg.add_text(cells[key])
