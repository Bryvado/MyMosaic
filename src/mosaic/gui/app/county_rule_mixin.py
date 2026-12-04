"""Texas House county rule: its controls in Annealing Settings, the status
line under the run's readouts, and the County Rule view.

The counting and the phases live in ``mosaic.county_rule``; this is the half
that knows the widgets.
"""
from __future__ import annotations

import time

from mosaic import county_rule as CR

from ._common import _LEFT_W, dpg

# (header, pixel width, row key)
_RULE_COLS = [
    ("County",      150, "name"),
    ("Population",   95, "population"),
    ("Allowed",      70, "allowed"),
    ("Touching",     75, "touching"),
    ("Inside",       65, "inside"),
    ("Crossing",     75, "crossing"),
    ("Violations",   80, "violations"),
]
_VIEW_REFRESH_SECONDS = 1.0


class CountyRuleMixin:
    """The option's widgets and what they show during a run."""

    # ── Construction ──────────────────────────────────────────────────────────

    def _init_county_rule_state(self) -> None:
        self._rule_view_sig = None      # what the view's table was built from
        self._rule_view_at = 0.0        # when it was last rebuilt
        self._rule_line_shown = None    # the status line's current text

    def _build_county_rule_group(self) -> None:
        """The option's block in Annealing Settings."""
        self.theme.text("County Rule", "heading")
        self._rule_enabled = dpg.add_checkbox(
            label="Texas House county rule", default_value=False,
            callback=self._on_county_rule_toggle,
        )
        self._tooltip(
            self._rule_enabled,
            "Phase in a county-line constraint: a small county stays in one "
            "district, and a large county holds whole districts with at most "
            "one district crossing its line. Counted as violations (V); see "
            "Views > County Rule. Needs a County column.",
        )
        self._rule_needs_county = self.theme.text(
            "Needs a County column.", "muted", show=False)
        with dpg.group(tag="county_rule_controls", show=False):
            self.theme.text(
                "Free until Ramp start, where violations cost a little. "
                "During Ramp the cost grows and the count may not rise far "
                "above its lowest so far. From Lock on it may not rise at "
                "all.",
                "muted", wrap=430)
            self._rule_ramp = dpg.add_slider_int(
                label="Ramp start", default_value=30, min_value=0,
                max_value=100, format="%d %% of iterations", width=200,
                callback=self._on_county_rule_ramp,
            )
            self._rule_lock = dpg.add_slider_int(
                label="Lock at", default_value=70, min_value=0,
                max_value=100, format="%d %% of iterations", width=200,
                callback=self._on_county_rule_lock,
            )
            with dpg.tree_node(label="Advanced"):
                self._rule_weight_start = dpg.add_input_double(
                    label="Start weight (0 = automatic)", default_value=0.0,
                    min_value=0.0, min_clamped=True, width=120, step=0,
                    format="%.3f",
                )
                self._tooltip(
                    self._rule_weight_start,
                    "Score added per violation before Ramp start. Automatic "
                    "uses the current temperature, so one more violation is "
                    "accepted about as often as any other small step uphill.",
                )
                self._rule_weight_end = dpg.add_input_double(
                    label="End weight (x start)",
                    default_value=CR.DEFAULT_WEIGHT_END, min_value=1.0,
                    min_clamped=True, width=120, step=0, format="%.1f",
                )
                self._tooltip(
                    self._rule_weight_end,
                    "How many times the start weight a violation costs by "
                    "Lock. The weight grows geometrically across Ramp.",
                )

    def _build_county_rule_panel(self) -> None:
        width = sum(w for _, w, _ in _RULE_COLS) + 56   # columns + chrome
        with dpg.window(
            label="County Rule", tag="panel_county_rule",
            show=False, width=width, height=380, pos=[_LEFT_W + 100, 100],
            on_close=lambda: dpg.set_value(self._panel_rule_item, False),
        ):
            self._rule_view_summary = self.theme.text(
                "Counties with violations in the current plan.", "muted",
                wrap=width - 24)
            dpg.add_spacer(height=4)
            with dpg.table(
                tag="county_rule_table", header_row=True,
                borders_innerH=True, row_background=True,
                policy=dpg.mvTable_SizingFixedFit, scrollY=True,
                no_host_extendX=True, width=-1, height=-1,
            ):
                for label, w, _ in _RULE_COLS:
                    dpg.add_table_column(
                        label=label, width_fixed=True, init_width_or_weight=w,
                        no_resize=True, no_reorder=True)

    # ── Reading the widgets ───────────────────────────────────────────────────

    def _county_rule_config(self) -> CR.CountyRuleConfig:
        has_county = (self.runner is not None
                      and self.runner.county_array is not None)
        return CR.CountyRuleConfig(
            enabled=bool(dpg.get_value(self._rule_enabled)) and has_county,
            ramp_start=dpg.get_value(self._rule_ramp) / 100.0,
            lock=dpg.get_value(self._rule_lock) / 100.0,
            weight_start=float(dpg.get_value(self._rule_weight_start)),
            weight_end=float(dpg.get_value(self._rule_weight_end)),
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_county_rule_toggle(self, *_args) -> None:
        dpg.configure_item("county_rule_controls",
                           show=bool(dpg.get_value(self._rule_enabled)))

    def _on_county_rule_ramp(self, *_args) -> None:
        # Lock cannot come before Ramp start.
        if dpg.get_value(self._rule_lock) < dpg.get_value(self._rule_ramp):
            dpg.set_value(self._rule_lock, dpg.get_value(self._rule_ramp))

    def _on_county_rule_lock(self, *_args) -> None:
        if dpg.get_value(self._rule_ramp) > dpg.get_value(self._rule_lock):
            dpg.set_value(self._rule_ramp, dpg.get_value(self._rule_lock))

    def _on_panel_rule_toggle(self, *_args) -> None:
        dpg.configure_item("panel_county_rule",
                           show=dpg.get_value(self._panel_rule_item))
        self._rule_view_sig = None

    def _sync_county_rule_available(self, has_county: bool) -> None:
        """A map without a County column cannot use the rule or its view."""
        dpg.configure_item(self._rule_enabled, enabled=has_county)
        dpg.configure_item(self._rule_needs_county, show=not has_county)
        if not has_county and dpg.get_value(self._rule_enabled):
            dpg.set_value(self._rule_enabled, False)
            self._on_county_rule_toggle()
        dpg.configure_item(self._panel_rule_item, enabled=has_county)
        if not has_county and dpg.is_item_shown("panel_county_rule"):
            dpg.set_value(self._panel_rule_item, False)
            dpg.configure_item("panel_county_rule", show=False)
        self._rule_view_sig = None

    # ── Per frame ─────────────────────────────────────────────────────────────

    @staticmethod
    def _county_rule_line(phase: str, v: int, cap, rejects: int) -> str:
        if not phase:
            return ""
        cap_text = "no cap" if cap is None else f"cap {cap}"
        return (f"County rule: {CR.PHASE_LABELS.get(phase, phase)}, "
                f"V {v}, {cap_text}  ({rejects:,} refused)")

    def _update_county_rule(self) -> None:
        """The status line, and the view's table when it is open."""
        phase, v, cap, rejects = self.state.get(
            "rule_phase", "rule_V", "rule_cap", "rule_rejects")
        line = self._county_rule_line(phase, v, cap, rejects)
        if line != self._rule_line_shown:
            self._rule_line_shown = line
            dpg.set_value(self._rule_txt, line)
            dpg.configure_item(self._rule_txt, show=bool(line))
        self._update_county_rule_view()

    def _update_county_rule_view(self) -> None:
        if not self._panel_live("panel_county_rule"):
            return
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return
        with self.state._lock:
            assignment = self.state.current_assignment
            iteration = self.state.current_iteration
            n_districts = self.state.num_districts
        if assignment is None or len(assignment) != len(r.county_array):
            return
        sig = (id(assignment), iteration, n_districts)
        now = time.monotonic()
        if sig == self._rule_view_sig:
            return
        if (self._rule_view_sig is not None
                and now - self._rule_view_at < _VIEW_REFRESH_SECONDS):
            return
        self._rule_view_sig = sig
        self._rule_view_at = now

        n_districts = max(int(n_districts), int(assignment.max()) + 1)
        ideal = float(r.populations.sum()) / n_districts
        rows = [row for row in CR.county_table(
            assignment, r.county_array, r.populations, n_districts, ideal)
            if row["violations"] > 0]
        rows.sort(key=lambda row: (-row["violations"], row["county"]))
        names = r.county_names or []
        total = sum(row["violations"] for row in rows)
        dpg.set_value(
            self._rule_view_summary,
            f"V = {total} in {len(rows)} "
            f"{'county' if len(rows) == 1 else 'counties'} "
            f"(current plan). Ideal district population {ideal:,.0f}."
            if rows else
            "No violations: the current plan follows the county rule. "
            f"Ideal district population {ideal:,.0f}.")
        dpg.delete_item("county_rule_table", children_only=True, slot=1)
        for row in rows:
            c = row["county"]
            cells = {
                "name": names[c] if c < len(names) else str(c),
                "population": f"{row['population']:,.0f}",
                "allowed": str(row["allowed"]),
                "touching": str(row["touching"]),
                "inside": str(row["inside"]),
                "crossing": str(row["crossing"]),
                "violations": str(row["violations"]),
            }
            with dpg.table_row(parent="county_rule_table"):
                for _, _, key in _RULE_COLS:
                    dpg.add_text(cells[key])
