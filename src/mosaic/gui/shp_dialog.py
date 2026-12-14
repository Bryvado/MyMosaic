"""
Shapefile column-picker popup.

Shown after the shapefile is read but before the graph is built.
The user selects which column is Population, which is the Precinct ID,
an optional County column, optional Sub-units (cities / towns, for
Wasserman rule 5) with a column naming them, and up to two DEM/GOP election
pairs (each with a Year, required when there are two).
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Optional

import dearpygui.dearpygui as dpg

from mosaic.gui.theme import ThemeManager
from mosaic.io.inspect import ShapefileConfig, ShapefileInspection
from mosaic.io.validate import MAX_ELECTIONS

log = logging.getLogger("mosaic")

_W = 580
_H = 880

# Demographics dropdowns: (internal group key, display label). "white" is
# selectable but never scored -- it
# feeds the map's demographic overlay, where leaving it derived mislabels a
# precinct's plurality (a 30%-white/15%-other precinct read as 45% white).
_DEMO_FIELDS: tuple[tuple[str, str], ...] = (
    ("total", "Total"),
    ("white", "White"),
    ("black", "Black"),
    ("latino", "Latino"),
    ("asian", "Asian"),
)

# Race groups, in display order, that make up the "Other" residual.
_NAMED_RACES: tuple[str, ...] = ("white", "black", "latino", "asian")


class ShapefileDialog:
    """Manages the shapefile setup modal popup."""

    def __init__(
        self,
        confirm_cb: Callable[[ShapefileInspection, ShapefileConfig], None],
        cancel_cb: Callable[[], None],
        theme: ThemeManager,
    ):
        self._confirm_cb = confirm_cb
        self._cancel_cb = cancel_cb
        self.theme = theme
        self._inspection: Optional[ShapefileInspection] = None
        self._viewport_size = None

        # Election row tracking: monotonic index + list of active indices
        self._election_next_id: int = 0
        self._election_active: list[int] = []

        # DPG item tags for required fields (set during build)
        self._file_text: int | str = ""
        self._status_text: int | str = ""
        self._pop_combo: int | str = ""
        self._pop_info: int | str = ""
        self._id_combo: int | str = ""
        self._id_info: int | str = ""
        self._county_combo: int | str = ""
        self._county_info: int | str = ""
        self._subunit_combo: int | str = ""
        self._subunit_info: int | str = ""
        self._subunit_name_combo: int | str = ""
        # Demographics: group -> combo tag (labels Total/White/Black/Latino/Asian).
        self._demo_combos: dict[str, int | str] = {}
        self._demo_info: int | str = ""
        self._confirm_err: int | str = ""

    # ── Construction ──────────────────────────────────────────────────────────

    def build(self, vp_w: int, vp_h: int) -> None:
        """Build the DPG window. Call once during app setup()."""
        px = (vp_w - _W) // 2
        py = (vp_h - _H) // 2

        with dpg.window(
            tag="shp_dialog",
            label="Shapefile Setup",
            modal=True, no_close=True, no_resize=True, show=False,
            width=_W, height=_H,
            pos=[px, py],
            no_scrollbar=False,
        ):
            # ── File / integrity header ───────────────────────────────────────
            self._file_text = dpg.add_text("No file selected", wrap=_W - 44)
            self._status_text = self.theme.text("", "muted", wrap=_W - 44)
            dpg.add_separator()

            # ── Required columns ─────────────────────────────────────────────
            self.theme.text("Required Columns", "heading")
            dpg.add_spacer(height=4)

            with dpg.group(horizontal=True):
                self.theme.text("Population:  ", "secondary")
                self._pop_combo = dpg.add_combo(
                    items=[], default_value="",
                    width=260,
                    callback=self._on_pop_change,
                )
            self._pop_info = self.theme.text(
                "Select a numeric population column",
                "dialog_muted", indent=14,
            )

            dpg.add_spacer(height=6)

            with dpg.group(horizontal=True):
                self.theme.text("Precinct ID: ", "secondary")
                self._id_combo = dpg.add_combo(
                    items=[], default_value="",
                    width=260,
                    callback=self._on_id_change,
                )
            self._id_info = self.theme.text(
                "Select the unique precinct identifier column",
                "dialog_muted", indent=14,
            )

            dpg.add_separator()

            # ── Optional ─────────────────────────────────────────────────────
            self.theme.text("Optional", "heading")
            dpg.add_spacer(height=4)

            with dpg.group(horizontal=True):
                self.theme.text("County:      ", "secondary")
                self._county_combo = dpg.add_combo(
                    items=[], default_value="(none)",
                    width=260,
                    callback=self._on_county_change,
                )
            self.theme.text(
                "  Required for county splits scoring, county-edge bias, and county overlay",
                "disabled", indent=14,
            )
            self._county_info = self.theme.text("", "dialog_muted", indent=14)

            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                self.theme.text("Sub-units (cities/towns):", "secondary")
                self._subunit_combo = dpg.add_combo(
                    items=[], default_value="(none)",
                    width=180,
                    callback=self._on_subunit_change,
                )
            with dpg.group(horizontal=True, indent=14):
                self.theme.text("Sub-unit name:", "secondary")
                self._subunit_name_combo = dpg.add_combo(
                    items=[], default_value="(none)",
                    width=180,
                    callback=self._on_subunit_change,
                )
            self.theme.text(
                "  Wasserman rule 5. A string or integer column; \"none\" or "
                "empty means not in any sub-unit. The name column (place_nm) "
                "labels them in the Rule compliance card.",
                "disabled", indent=14, wrap=_W - 60,
            )
            self._subunit_info = self.theme.text("", "dialog_muted", indent=14,
                                                 wrap=_W - 60)

            dpg.add_separator()

            # ── Elections ────────────────────────────────────────────────────
            self.theme.text("Elections", "heading")
            self.theme.text(
                "  Required for partisan scoring (Mean-Median, Efficiency Gap, etc.)",
                "disabled",
            )
            dpg.add_spacer(height=4)
            with dpg.group(tag="shp_elections_scroll"):
                self.theme.track(
                    dpg.add_text(
                        "No elections added.",
                        tag="shp_no_elections_text",
                    ),
                    "dialog_muted",
                )
            dpg.add_spacer(height=2)
            with dpg.group(horizontal=True):
                dpg.add_button(
                    tag="shp_add_election_btn",
                    label="+ Add Election",
                    callback=self._on_add_election,
                    width=130,
                )
                self.theme.text(
                    "  (up to two; add a second for trend scoring)", "disabled")

            dpg.add_separator()

            # ── Demographics ─────────────────────────────────────────────────
            self.theme.text("Demographics", "heading")
            self.theme.text(
                "  Required for the demographic scores.",
                "disabled",
            )
            dpg.add_spacer(height=4)
            # Table so the dropdowns share one left edge regardless of label width.
            with dpg.table(header_row=False, policy=dpg.mvTable_SizingFixedFit,
                           no_host_extendX=True,
                           borders_innerH=False, borders_outerH=False,
                           borders_innerV=False, borders_outerV=False):
                dpg.add_table_column(width_fixed=True, init_width_or_weight=80)
                dpg.add_table_column(width_fixed=True, init_width_or_weight=248)
                for group, label in _DEMO_FIELDS:
                    with dpg.table_row():
                        self.theme.text(label + ":", "secondary")
                        self._demo_combos[group] = dpg.add_combo(
                            items=["(none)"], default_value="(none)",
                            width=240,
                            callback=self._on_demo_change,
                        )
            # Wrapped: with White and Other the summary outgrows one line.
            self._demo_info = self.theme.text("", "dialog_muted", indent=14,
                                              wrap=_W - 44)

            dpg.add_separator()

            # ── Footer ───────────────────────────────────────────────────────
            # The error row is hidden until it has text: shown-but-empty it still
            # holds a full line, which is most of the gap above the buttons.
            self._confirm_err = self.theme.text("", "error", show=False)
            dpg.add_spacer(height=3)
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Confirm and Load",
                    callback=self._on_confirm_click,
                    width=148,
                )
                dpg.add_spacer(width=8)
                dpg.add_button(
                    label="Cancel",
                    callback=self._on_cancel_click,
                    width=80,
                )

    def fit_to_viewport(self, width: int, height: int) -> None:
        """Keep the setup window and its scrollable contents within the app."""
        size = (width, height)
        if size == self._viewport_size:
            return
        self._viewport_size = size
        dialog_w = min(_W, max(100, width - 40))
        dialog_h = min(_H, max(100, height - 40))
        dpg.configure_item("shp_dialog", width=dialog_w, height=dialog_h,
                           pos=[max(0, (width - dialog_w) // 2),
                                max(0, (height - dialog_h) // 2)])

    def _set_confirm_err(self, msg: str = "") -> None:
        """Set (or clear) the footer error, hiding the row when there is nothing
        to say so it takes no vertical space."""
        dpg.set_value(self._confirm_err, msg)
        dpg.configure_item(self._confirm_err, show=bool(msg))

    # ── Populate ──────────────────────────────────────────────────────────────

    def populate(self, inspection: ShapefileInspection) -> None:
        """Fill the dialog with data from a completed inspection. Call on main thread."""
        self._inspection = inspection

        # Clear any leftover election rows from a previous load
        for i in list(self._election_active):
            if dpg.does_item_exist(f"shp_elec_{i}_row"):
                dpg.delete_item(f"shp_elec_{i}_row")
        self._election_active = []
        self._election_next_id = 0
        dpg.configure_item("shp_no_elections_text", show=True)
        dpg.configure_item("shp_add_election_btn", enabled=True)

        # ── Header ────────────────────────────────────────────────────────────
        dpg.set_value(self._file_text, f"File: {inspection.path}")

        if inspection.load_error:
            dpg.set_value(self._status_text,
                          f"Error: {inspection.load_error}")
            self.theme.retoken(self._status_text, "error")
            dpg.configure_item("shp_dialog", show=True)
            return

        strict_bad = (inspection.geometry_null
                      + inspection.geometry_wrong_type
                      + inspection.geometry_zero_area)
        if strict_bad > 0:
            parts: list[str] = []
            if inspection.geometry_null:
                parts.append(f"{inspection.geometry_null} null/empty")
            if inspection.geometry_wrong_type:
                parts.append(f"{inspection.geometry_wrong_type} non-polygon")
            if inspection.geometry_zero_area:
                parts.append(f"{inspection.geometry_zero_area} zero-area")
            status_str = (f"{inspection.n_precincts:,} precincts  |  "
                          f"blocking: {', '.join(parts)}")
            status_token = "error"
        elif inspection.geometry_invalid == 0:
            status_str = (f"{inspection.n_precincts:,} precincts loaded  |  "
                          f"all geometries valid")
            status_token = "ok"
        else:
            status_str = (f"{inspection.n_precincts:,} precincts  |  "
                          f"{inspection.geometry_invalid} invalid geometr"
                          + ("y" if inspection.geometry_invalid == 1 else "ies")
                          + " (informational — does not block load)")
            status_token = "warning"

        dpg.set_value(self._status_text, status_str)
        self.theme.retoken(self._status_text, status_token)

        # ── Populate combos ───────────────────────────────────────────────────
        cols = inspection.columns
        dpg.configure_item(self._pop_combo, items=cols)
        dpg.configure_item(self._id_combo, items=cols)
        dpg.configure_item(self._county_combo, items=["(none)"] + cols)
        dpg.configure_item(self._subunit_combo, items=["(none)"] + cols)
        dpg.configure_item(self._subunit_name_combo, items=["(none)"] + cols)
        dpg.set_value(self._subunit_combo, "(none)")
        # The name column is only used with a sub-unit column; place_nm is
        # the usual name, so it is offered first when the file has it.
        name_hint = next((c for c in cols if c.lower() == "place_nm"), "(none)")
        dpg.set_value(self._subunit_name_combo, name_hint)
        self._on_subunit_change(None, None)

        # Apply auto-detected hints
        if inspection.hint_pop_col:
            dpg.set_value(self._pop_combo, inspection.hint_pop_col)
            self._on_pop_change(None, inspection.hint_pop_col)
        else:
            dpg.set_value(self._pop_combo, "")
            dpg.set_value(self._pop_info, "Select a numeric population column")

        if inspection.hint_id_col:
            dpg.set_value(self._id_combo, inspection.hint_id_col)
            self._on_id_change(None, inspection.hint_id_col)
        else:
            dpg.set_value(self._id_combo, "")
            dpg.set_value(self._id_info, "Select the unique precinct identifier column")

        if inspection.hint_county_col:
            dpg.set_value(self._county_combo, inspection.hint_county_col)
            self._on_county_change(None, inspection.hint_county_col)
        else:
            dpg.set_value(self._county_combo, "(none)")
            dpg.set_value(self._county_info, "")

        # Auto-detected election: add a row and fill in the DEM/GOP columns.
        if inspection.hint_election:
            dem_col, gop_col = inspection.hint_election
            self._on_add_election()
            if self._election_active:
                i = self._election_active[-1]
                dpg.set_value(f"shp_elec_{i}_dem", dem_col)
                dpg.set_value(f"shp_elec_{i}_gop", gop_col)
                self._on_election_change(None, None, i)

        # Demographics: populate each dropdown and smart-infer the default from
        # the detected hints (partial is fine). Nothing is scored until confirmed.
        hint_race = inspection.hint_race or {}
        for group, _ in _DEMO_FIELDS:
            dpg.configure_item(self._demo_combos[group], items=["(none)"] + cols)
            dpg.set_value(self._demo_combos[group], hint_race.get(group, "(none)"))
        self._on_demo_change(None, None)

        self._set_confirm_err()
        dpg.configure_item("shp_dialog", show=True)

    # ── Column-change callbacks ───────────────────────────────────────────────

    def _on_pop_change(self, sender, app_data) -> None:
        col = app_data
        if not col or self._inspection is None:
            return
        info = self._inspection.column_info.get(col)
        if info is None:
            return
        if not info.is_numeric:
            dpg.set_value(
                self._pop_info,
                f"  Warning: '{col}' is not numeric (dtype: {info.dtype})")
            self.theme.retoken(self._pop_info, "warning")
        else:
            pop_total = info.col_sum or 0.0
            null_str = f"  |  {info.n_null} null values" if info.n_null else ""
            dpg.set_value(self._pop_info, f"  Total population: {pop_total:,.0f}{null_str}")
            self.theme.retoken(self._pop_info, "ok")

    def _on_id_change(self, sender, app_data) -> None:
        col = app_data
        if not col or self._inspection is None:
            return
        info = self._inspection.column_info.get(col)
        if info is None:
            return
        n = self._inspection.n_precincts
        if info.n_unique == n:
            dpg.set_value(self._id_info,
                          f"  {info.n_unique:,} unique IDs")
            self.theme.retoken(self._id_info, "ok")
        else:
            dupes = n - info.n_unique
            dpg.set_value(self._id_info,
                          f"  {info.n_unique:,} unique / {n:,} total — "
                          f"Warning: {dupes:,} duplicate value(s)")
            self.theme.retoken(self._id_info, "warning")

    def _on_county_change(self, sender, app_data) -> None:
        col = app_data
        if self._inspection is None:
            return
        if not col or col == "(none)":
            dpg.set_value(self._county_info,
                          "  County splits, county bias, and county overlay will be disabled")
            self.theme.retoken(self._county_info, "dialog_muted")
            return
        info = self._inspection.column_info.get(col)
        if info is None:
            return
        dpg.set_value(self._county_info,
                      f"  {info.n_unique:,} unique county values found")
        self.theme.retoken(self._county_info, "ok")

    def _on_subunit_change(self, sender, app_data) -> None:
        if self._inspection is None:
            return
        col = dpg.get_value(self._subunit_combo)
        if not col or col == "(none)":
            dpg.set_value(self._subunit_info,
                          "  No sub-units: Wasserman rule 5 is off")
            self.theme.retoken(self._subunit_info, "dialog_muted")
            return
        from mosaic.io.validate import check_subunit_column
        problem = check_subunit_column(self._inspection, col)
        if problem:
            dpg.set_value(self._subunit_info, "  " + problem)
            self.theme.retoken(self._subunit_info, "error")
            return
        gdf = self._inspection.gdf
        from mosaic.scoring.subunit_splits import parse_subunits
        ids, _labels = parse_subunits(gdf[col].values)
        n_sub = int(ids.max()) + 1 if len(ids) and ids.max() >= 0 else 0
        n_none = int((ids < 0).sum())
        dpg.set_value(self._subunit_info,
                      f"  {n_sub:,} sub-units; {n_none:,} units in none")
        self.theme.retoken(self._subunit_info, "ok" if n_sub else "warning")

    # ── Election management ───────────────────────────────────────────────────

    def _on_add_election(self) -> None:
        if self._inspection is None or self._inspection.gdf is None:
            return
        if len(self._election_active) >= MAX_ELECTIONS:
            return

        i = self._election_next_id
        self._election_next_id += 1
        self._election_active.append(i)

        dpg.configure_item("shp_no_elections_text", show=False)
        dpg.configure_item(
            "shp_add_election_btn",
            enabled=len(self._election_active) < MAX_ELECTIONS)

        cols = self._inspection.columns
        row_tag = f"shp_elec_{i}_row"
        hrow_tag = f"shp_elec_{i}_hrow"
        info_tag = f"shp_elec_{i}_info"

        dpg.add_group(tag=row_tag, parent="shp_elections_scroll")
        dpg.add_group(tag=hrow_tag, parent=row_tag, horizontal=True)

        self.theme.track(
            dpg.add_text("DEM:", parent=hrow_tag),
            "dem",
        )
        dpg.add_combo(
            tag=f"shp_elec_{i}_dem",
            items=cols, default_value="",
            width=118, parent=hrow_tag,
            callback=self._on_election_change,
            user_data=i,
        )
        self.theme.track(
            dpg.add_text(" GOP:", parent=hrow_tag),
            "gop",
        )
        dpg.add_combo(
            tag=f"shp_elec_{i}_gop",
            items=cols, default_value="",
            width=118, parent=hrow_tag,
            callback=self._on_election_change,
            user_data=i,
        )
        self.theme.track(
            dpg.add_text(" Year:", parent=hrow_tag),
            "secondary",
        )
        # Text, not an integer box: blank has to mean "not given", which is
        # fine for one election and an error for two.
        dpg.add_input_text(
            tag=f"shp_elec_{i}_year",
            default_value="", hint="e.g. 2024", decimal=True, no_spaces=True,
            width=62, parent=hrow_tag,
        )
        dpg.add_button(
            label="Remove",
            parent=hrow_tag,
            callback=self._on_remove_election,
            user_data=i,
            width=62,
        )
        self.theme.track(
            dpg.add_text("", tag=info_tag, parent=row_tag),
            "dialog_muted",
        )
        dpg.add_spacer(height=3, parent=row_tag)

    def _on_remove_election(self, sender, app_data, user_data) -> None:
        i = user_data
        if dpg.does_item_exist(f"shp_elec_{i}_row"):
            dpg.delete_item(f"shp_elec_{i}_row")
        if i in self._election_active:
            self._election_active.remove(i)
        if not self._election_active:
            dpg.configure_item("shp_no_elections_text", show=True)
        dpg.configure_item(
            "shp_add_election_btn",
            enabled=len(self._election_active) < MAX_ELECTIONS)

    def _on_election_change(self, sender, app_data, user_data) -> None:
        i = user_data
        dem_col = dpg.get_value(f"shp_elec_{i}_dem")
        gop_col = dpg.get_value(f"shp_elec_{i}_gop")
        info_tag = f"shp_elec_{i}_info"
        gdf = self._inspection.gdf if self._inspection else None
        if gdf is None or not dem_col or not gop_col:
            return
        if dem_col in gdf.columns and gop_col in gdf.columns:
            dem_sum = int(gdf[dem_col].sum())
            gop_sum = int(gdf[gop_col].sum())
            total = dem_sum + gop_sum
            dpg.set_value(info_tag,
                          f"  Dem: {dem_sum:,}  |  Rep: {gop_sum:,}  |  "
                          f"Total: {total:,}")

    # ── Demographics ──────────────────────────────────────────────────────────

    def _demographics_selection(self) -> dict:
        """Current {group: col} for the non-(none) demographic dropdowns."""
        out: dict[str, str] = {}
        for group, _ in _DEMO_FIELDS:
            v = dpg.get_value(self._demo_combos[group])
            if v and v != "(none)":
                out[group] = v
        return out

    def _election_pairs(self) -> list[tuple[str, str]]:
        """Complete (dem, gop) column pairs from the election rows."""
        out: list[tuple[str, str]] = []
        for i in self._election_active:
            dem = dpg.get_value(f"shp_elec_{i}_dem")
            gop = dpg.get_value(f"shp_elec_{i}_gop")
            if dem and gop:
                out.append((dem, gop))
        return out

    def _election_year(self, i: int) -> Optional[int]:
        """The year typed in row ``i``; None when blank or not a whole number."""
        text = str(dpg.get_value(f"shp_elec_{i}_year") or "").strip()
        try:
            return int(text) if text else None
        except ValueError:
            return None

    def _election_rows(self) -> list[tuple[str, str, Optional[int]]]:
        """Every election row as (dem, gop, year), complete or not."""
        return [(dpg.get_value(f"shp_elec_{i}_dem") or "",
                 dpg.get_value(f"shp_elec_{i}_gop") or "",
                 self._election_year(i))
                for i in self._election_active]

    def _election_years(self) -> list[Optional[int]]:
        """Years parallel to ``_election_pairs()``; empty when none is given."""
        years = [year for dem, gop, year in self._election_rows() if dem and gop]
        return years if any(y is not None for y in years) else []

    def _on_demo_change(self, sender, app_data) -> None:
        sel = self._demographics_selection()
        gdf = self._inspection.gdf if self._inspection else None
        if "total" not in sel or gdf is None or sel["total"] not in gdf.columns:
            dpg.set_value(
                self._demo_info,
                "  Choose Total and at least one scored group.",
            )
            self.theme.retoken(self._demo_info, "dialog_muted")
            return
        # Validate before summarising: a non-numeric pick has no meaningful sum
        # (pandas concatenates strings, and float() of the result is inf).
        from mosaic.io.validate import check_demographics
        errs, warns = check_demographics(
            self._inspection, sel, pop_col=dpg.get_value(self._pop_combo),
            vote_cols=self._election_pairs())
        if errs:
            dpg.set_value(self._demo_info, "  " + errs[0])
            self.theme.retoken(self._demo_info, "error")
            return

        # Sums come from the inspection, which only records them for numeric
        # columns, rather than from a live gdf sum.
        def _total(col: str) -> float:
            info = self._inspection.column_info.get(col)
            v = float(info.col_sum) if info and info.col_sum is not None else 0.0
            return v if math.isfinite(v) else 0.0

        tot = _total(sel["total"])
        parts = [f"Total {int(tot):,}"]
        named = 0.0
        for group, label in _DEMO_FIELDS:
            if group == "total" or group not in sel:
                continue
            if tot > 0:
                v = _total(sel[group])
                if group in _NAMED_RACES:
                    named += v
                parts.append(f"{label} {v / tot:.1%}")
        if tot > 0 and named > 0.0:
            # Residual: everyone in no named group (Native, multiracial, other).
            # Floored at 0 because Latino ethnicity can cross racial categories,
            # so the named columns overlap and can sum past the total.
            parts.append(f"Other {max(tot - named, 0.0) / tot:.1%}")
        summary = "  " + "  |  ".join(parts)
        if warns:
            dpg.set_value(self._demo_info, summary + "\n  " + "\n  ".join(warns))
            self.theme.retoken(self._demo_info, "warning")
        else:
            dpg.set_value(self._demo_info, summary)
            self.theme.retoken(self._demo_info, "ok")

    # ── Confirm / Cancel ──────────────────────────────────────────────────────

    def _collect_config(self) -> Optional[ShapefileConfig]:
        pop_col = dpg.get_value(self._pop_combo)
        id_col  = dpg.get_value(self._id_combo)
        county_val = dpg.get_value(self._county_combo)
        county_col = None if (not county_val or county_val == "(none)") else county_val
        sub_val = dpg.get_value(self._subunit_combo)
        subunit_col = None if (not sub_val or sub_val == "(none)") else sub_val
        name_val = dpg.get_value(self._subunit_name_combo)
        subunit_name_col = (None if subunit_col is None or not name_val
                            or name_val == "(none)" else name_val)

        return ShapefileConfig(
            pop_col=pop_col,
            id_col=id_col,
            county_col=county_col,
            subunit_col=subunit_col,
            subunit_name_col=subunit_name_col,
            elections=self._election_pairs(),
            election_years=self._election_years(),
            demographics=(self._demographics_selection() or None),
        )

    def _on_confirm_click(self) -> None:
        if self._inspection is None:
            return

        config = self._collect_config()
        insp = self._inspection

        if not config.pop_col:
            self._set_confirm_err("Please select a Population column.")
            return
        if not config.id_col:
            self._set_confirm_err("Please select a Precinct ID column.")
            return
        # A single half-filled row is ignored, as it always was; rules about
        # the rows as a set (both columns, a year each) start at two.
        rows = self._election_rows()
        if len(rows) >= 2:
            from mosaic.io.validate import check_elections
            election_issues = check_elections(rows)
            if election_issues:
                self._set_confirm_err(election_issues[0])
                return
        # Demographics: all-none is fine (scores just unavailable); a partial
        # selection is not -- require Total + at least one race, or clear it.
        if config.demographics:
            from mosaic.io.validate import check_demographics
            demo_err, _ = check_demographics(
                insp, config.demographics, pop_col=config.pop_col,
                vote_cols=config.elections)
            if demo_err:
                self._set_confirm_err(demo_err[0] + " Or clear all demographic fields.")
                return

        from mosaic.io.validate import check_columns, check_geometry
        geom_issues = check_geometry(insp)
        if geom_issues:
            self._set_confirm_err(geom_issues[0])
            return
        col_issues = check_columns(
            insp,
            pop_col=config.pop_col,
            vote_cols=config.elections,
            county_col=config.county_col,
        )
        if col_issues:
            self._set_confirm_err(col_issues[0])
            return
        if config.subunit_col:
            from mosaic.io.validate import check_subunit_column
            problem = check_subunit_column(insp, config.subunit_col)
            if problem:
                self._set_confirm_err(problem)
                return

        dpg.configure_item("shp_dialog", show=False)
        self._confirm_cb(insp, config)

    def _on_cancel_click(self) -> None:
        dpg.configure_item("shp_dialog", show=False)
        self._cancel_cb()
