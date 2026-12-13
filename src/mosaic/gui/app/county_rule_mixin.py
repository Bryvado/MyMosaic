"""Texas House county rule: its controls (in the Rules menu's Texas House
county rule dialog), the status line under the run's readouts, the County
Rule Status window and the County Rule view.

The counting and the phases live in ``mosaic.county_rule`` (with the rule's
legal basis); this is the half that knows the widgets. Everything here reads
the run's state and the display tally (mosaic.excess_splits.CountyTally), and
nothing here is read back by the run, so none of it can change one.
"""
from __future__ import annotations

import numpy as np

from mosaic import county_rule as CR
from mosaic.excess_splits import EXCESS_BINS
from mosaic.gui.state import AlgorithmStatus
from mosaic.history import RULE_LIMIT, RULE_V

from ._common import _LEFT_W, dpg

# (header, pixel width, row key)
_RULE_COLS = [
    ("County",         120, "name"),
    ("Population",      85, "population"),
    ("r",               50, "ratio"),
    ("Class",           70, "class"),
    ("Entitled / N",    80, "need"),
    ("Inside",          50, "inside"),
    ("Touching",        65, "touching"),
    ("Crossing",        65, "crossing"),
    ("Violations",      70, "violations"),
    ("Pieces to move", 180, "pieces"),
]

# The status window's two drawings, in pixels.
_HIST_W, _HIST_H = 300, 110
_SPARK_W, _SPARK_H = 300, 70
_BAR_LABELS = ("ideal", "1", "2", "3+")


class CountyRuleMixin:
    """The option's widgets and what they show during a run."""

    # ── Construction ──────────────────────────────────────────────────────────

    def _init_county_rule_state(self) -> None:
        self._rule_view_sig = None      # what the view's table was built from
        self._rule_view_iter = -1       # iteration it was built at
        self._rule_line_shown = None    # the status line's current text
        self._rule_status_sig = None    # what the status window shows
        self._rule_status_iter = -1
        self._rule_spark_sig = None     # (history generation, points)
        self._rule_bins: list[list[int]] = [[], [], [], []]   # counties per bar
        self._rule_bar_hover = None
        self._rule_reach_sig = None     # what the reach warning was worked from
        self._rule_reach_items: list = []   # (county, r, F) it lists

    def _build_county_rule_group(self) -> None:
        """The rule's controls, in the Texas House county rule dialog.

        The rule is on exactly when its rule set is active: Apply in the
        dialog turns it on and Rules > Clear rule set turns it off. The
        checkbox that holds that state stays out of sight, because presets,
        the configuration history and the run all read it.
        """
        self._rule_enabled = dpg.add_checkbox(
            label="Texas House county rule", default_value=False,
            callback=self._on_county_rule_toggle, show=False,
        )
        self._rule_needs_county = self.theme.text(
            "Needs a County column.", "muted", show=False)
        with dpg.group(tag="county_rule_controls"):
            self.theme.text(
                "Free until Ramp start, where violations cost a little. "
                "During Ramp the cost grows and the count may not rise far "
                "above its lowest so far. From Lock on it may not rise at "
                "all.",
                "muted", wrap=430)
            self._rule_legal = dpg.add_input_double(
                label="Legal variation (+/- %)",
                default_value=CR.DEFAULT_LEGAL_VARIATION * 100,
                min_value=0.0, max_value=50.0, min_clamped=True,
                max_clamped=True, width=120, step=0, format="%.2f",
            )
            self._tooltip(
                self._rule_legal,
                "The per-district deviation the law permits. Used only to "
                "classify counties (Exact fit / Small / Surplus) and to work "
                "out how many whole districts N an exact fit county may hold. "
                "The Population tolerance still governs which moves the run "
                "makes.",
            )
            # Exact fit counties the run's tolerance cannot divide into any
            # allowed N: the rule cannot reach zero with them.
            self._rule_reach_warning = self.theme.text(
                "", "warning", wrap=430, show=False)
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
                self._rule_repair_rate = dpg.add_input_double(
                    label="Repair rate at Lock", default_value=0.25,
                    min_value=0.0, max_value=1.0, min_clamped=True,
                    max_clamped=True, width=120, step=0, format="%.2f",
                )
                self._tooltip(
                    self._rule_repair_rate,
                    "Share of iterations in Lock that propose a repair move: "
                    "every district touching a county with violations is "
                    "re-drawn at once so the county meets the rule, then "
                    "scored and accepted like any other proposal. Ramp "
                    "rises to this from 0.02; Free proposes none. Lowered "
                    "automatically when attempts average over 50 ms.",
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
            self.theme.text(
                "Click a county to zoom the map to it, a piece to outline its "
                "district. Counted whether or not the run enforces the rule.",
                "muted", wrap=width - 24)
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

    def _build_county_rule_status(self) -> None:
        """The County Rule Status window: V, phase and deviation; the
        per-county histogram; the sparkline of V over the run. Shown only
        while the option is on."""
        with dpg.window(
            label="County Rule Status", tag="panel_rule_status",
            show=False, width=_HIST_W + 30, height=420,
            pos=[_LEFT_W + 60, 80],
            on_close=lambda: dpg.set_value(self._panel_rule_status_item,
                                           False),
        ):
            with dpg.group(horizontal=True):
                self._rule_status_v = dpg.add_text("--")
                font = self.theme.value_font()
                if font:
                    dpg.bind_item_font(self._rule_status_v, font)
                self._rule_status_ideal = self.theme.text("ideal: 0", "muted")
            self._rule_status_phase = dpg.add_text("Phase: --")
            self._rule_status_repairs = dpg.add_text(
                "Repairs: 0 tried / 0 valid / 0 accepted")
            self._tooltip(self._rule_status_repairs,
                          "Repair moves over the last 10,000 iterations.")
            with dpg.group(horizontal=True):
                self._rule_status_dev = dpg.add_text("Total deviation --")
                self.theme.text(
                    f"{CR.DEVIATION_REFERENCE:.0%} reference", "muted")
            dpg.add_spacer(height=4)
            self._rule_hist = dpg.add_drawlist(_HIST_W, _HIST_H)
            self._rule_hist_caption = self.theme.text(
                "0 contested counties", "muted")
            # The hovered bar's counties (a drawing cannot carry a tooltip).
            self._rule_hist_tip = self.theme.text(
                "Hover a bar to list its counties; click it to show them on "
                "the map.", "muted", wrap=_HIST_W)
            dpg.add_spacer(height=4)
            self.theme.text("V over the run", "muted")
            self._rule_spark = dpg.add_drawlist(_SPARK_W, _SPARK_H)
            self.theme.text(
                "Dashed: the most V the ratchet allows (cap + slack), from "
                "Ramp start. Tick: Lock.", "muted", wrap=_HIST_W)
        # Registries live outside any window.
        with dpg.item_handler_registry() as handlers:
            dpg.add_item_hover_handler(callback=self._on_rule_hist_hover)
            dpg.add_item_clicked_handler(callback=self._on_rule_hist_click)
        dpg.bind_item_handler_registry(self._rule_hist, handlers)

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
            legal_variation=float(dpg.get_value(self._rule_legal)) / 100.0,
            repair_rate=float(dpg.get_value(self._rule_repair_rate)),
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_county_rule_toggle(self, *_args) -> None:
        on = bool(dpg.get_value(self._rule_enabled))
        # The rule set is active exactly when the rule is on (a preset or a
        # restored configuration may turn it on).
        self._sync_house_rule_set(on)
        # The status window comes and goes with the option.
        dpg.configure_item(self._panel_rule_status_item, enabled=on)
        dpg.set_value(self._panel_rule_status_item, on)
        dpg.configure_item("panel_rule_status", show=on)
        self._rule_status_sig = None
        self._rule_spark_sig = None

    def _on_panel_rule_status_toggle(self, *_args) -> None:
        show = (bool(dpg.get_value(self._panel_rule_status_item))
                and bool(dpg.get_value(self._rule_enabled)))
        dpg.set_value(self._panel_rule_status_item, show)
        dpg.configure_item("panel_rule_status", show=show)
        self._rule_status_sig = None
        self._rule_spark_sig = None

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
        self._rule_view_iter = -1

    def _sync_county_rule_available(self, has_county: bool) -> None:
        """A map without a County column cannot use the rule or its view."""
        dpg.configure_item(self._rule_enabled, enabled=has_county)
        dpg.configure_item(self._rule_needs_county, show=not has_county)
        if not has_county and dpg.get_value(self._rule_enabled):
            dpg.set_value(self._rule_enabled, False)
            self._on_county_rule_toggle()
        dpg.configure_item(self._panel_rule_item, enabled=has_county)
        self._rule_status_sig = None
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
        """The status line, the status window and the view, when open."""
        phase, v, cap, rejects = self.state.get(
            "rule_phase", "rule_V", "rule_cap", "rule_rejects")
        line = self._county_rule_line(phase, v, cap, rejects)
        if line != self._rule_line_shown:
            self._rule_line_shown = line
            dpg.set_value(self._rule_txt, line)
            dpg.configure_item(self._rule_txt, show=bool(line))
        self._update_rule_reach_warning()
        tried, valid, taken = self.state.get("rule_repairs")[0]
        repairs = (f"Repairs: {tried:,} tried / {valid:,} valid / "
                   f"{taken:,} accepted")
        if repairs != dpg.get_value(self._rule_status_repairs):
            dpg.set_value(self._rule_status_repairs, repairs)
        self._update_county_rule_status()
        self._update_county_rule_view()

    def _rule_legal_variation(self) -> float:
        """The v the rule's classes use: the run's while it has one (fixed at
        its start), else the Legal variation box."""
        v = self.state.get("rule_legal")[0]
        if v is not None:
            return float(v)
        try:
            return float(dpg.get_value(self._rule_legal)) / 100.0
        except Exception:
            return CR.DEFAULT_LEGAL_VARIATION

    def _rule_run_tolerance(self) -> float:
        """The run's population tolerance: the run's own while one is in
        flight (after any Tolerance Ratchet step), else the Population
        tolerance box."""
        with self.state._lock:
            live = (self.state.rule_legal is not None
                    and self.state.status in (AlgorithmStatus.RUNNING,
                                              AlgorithmStatus.PAUSED))
            active = self.state.active_pop_tolerance
        if live and active:
            return float(active)
        try:
            return float(dpg.get_value(self._tolerance)) / 100.0
        except Exception:
            return float(self.state.get("pop_tolerance")[0] or 0.0)

    def rule_unreachable(self) -> list:
        """(county, r, F) for each exact fit county the run's tolerance
        cannot divide into any N in F; [] without counties."""
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return []
        try:
            k = int(dpg.get_value(self._num_districts))
        except Exception:
            k = int(self.state.get("num_districts")[0] or 0)
        if k < 1:
            return []
        legal = self._rule_legal_variation()
        tol = self._rule_run_tolerance()
        sig = (id(r.county_array), id(r.populations), k, legal, tol)
        if sig != self._rule_reach_sig:
            self._rule_reach_sig = sig
            pops = np.bincount(r.county_array, weights=r.populations)
            self._rule_reach_items = CR.unreachable(
                pops, float(r.populations.sum()) / k, legal, tol)
        return self._rule_reach_items

    def rule_reach_text(self) -> str:
        items = self.rule_unreachable()
        if not items:
            return ""
        names = self.runner.county_names if self.runner else None
        return (CR.unreachable_text(items, names)
                + f" Run tolerance {self._rule_run_tolerance() * 100:.2f}%, "
                  f"legal variation "
                  f"{self._rule_legal_variation() * 100:.2f}%.")

    def _update_rule_reach_warning(self) -> None:
        """The warning under Legal variation, shown while the option is on
        and some exact fit county cannot be divided at the run tolerance."""
        on = bool(dpg.get_value(self._rule_enabled))
        text = self.rule_reach_text() if on else ""
        if text != dpg.get_value(self._rule_reach_warning):
            dpg.set_value(self._rule_reach_warning, text)
        if bool(text) != dpg.is_item_shown(self._rule_reach_warning):
            dpg.configure_item(self._rule_reach_warning, show=bool(text))

    # ── The status window ─────────────────────────────────────────────────────

    @staticmethod
    def rule_headline(v: int) -> str:
        return "meets rule" if v == 0 else f"V {v:,}"

    @staticmethod
    def total_deviation(assignment, populations, n_districts):
        """(total, largest over, largest under) in percent of the ideal."""
        pops = np.bincount(assignment, weights=populations,
                           minlength=n_districts)[:n_districts]
        ideal = float(populations.sum()) / max(n_districts, 1)
        dev = pops / ideal - 1.0
        over = max(0.0, float(dev.max())) * 100
        under = max(0.0, float(-dev.min())) * 100
        return over + under, over, under

    def _update_county_rule_status(self) -> None:
        if not self._panel_live("panel_rule_status"):
            return
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return
        with self.state._lock:
            assignment = self.state.current_assignment
            iteration = self.state.current_iteration
            n_districts = self.state.num_districts
            status = self.state.status
            phase = self.state.rule_phase
            cap = self.state.rule_cap
            limit = self.state.rule_limit
        if assignment is not None and len(assignment) == len(r.county_array):
            running = status in (AlgorithmStatus.RUNNING,
                                 AlgorithmStatus.PARTITIONING)
            legal = self._rule_legal_variation()
            sig = (id(assignment), iteration, n_districts, legal, phase, cap)
            if self._county_view_due(
                    (self._rule_status_iter, self._rule_status_sig), sig,
                    running, iteration):
                self._rule_status_sig = sig
                self._rule_status_iter = iteration
                n = max(int(n_districts), int(assignment.max()) + 1)
                tally = self._county_tally_for(assignment, n)
                if tally is not None:
                    self._show_rule_status(tally, assignment, n, phase, cap,
                                           limit)
        self._draw_rule_sparkline()

    def _show_rule_status(self, tally, assignment, n_districts, phase, cap,
                          limit) -> None:
        v = tally.V
        dpg.set_value(self._rule_status_v, self.rule_headline(v))
        dpg.configure_item(self._rule_status_ideal, show=v != 0)
        if phase:
            text = f"Phase: {CR.PHASE_LABELS.get(phase, phase)}"
            if cap is not None:
                text += f", cap {cap}"
                if limit is not None and limit != cap:
                    text += f" (+{limit - cap} slack)"
        else:
            text = "Phase: not running"
        dpg.set_value(self._rule_status_phase, text)
        total, over, under = self.total_deviation(
            assignment, self.runner.populations, n_districts)
        dpg.set_value(self._rule_status_dev,
                      f"Total deviation {total:.2f}% "
                      f"(+{over:.2f} / -{under:.2f})")
        viol = tally.violations
        contested = tally.contested()
        bins = [[], [], [], []]
        for c in np.flatnonzero(contested):
            bins[min(int(viol[c]), 3)].append(int(c))
        self._rule_bins = bins
        self._draw_rule_histogram([len(b) for b in bins])
        n = int(contested.sum())
        dpg.set_value(self._rule_hist_caption,
                      f"{n} contested {'county' if n == 1 else 'counties'}")

    def _bar_color(self, i: int):
        if i == 0:
            return tuple(self.theme.color("muted"))[:3]
        return EXCESS_BINS[i - 1][2]

    def _draw_rule_histogram(self, counts) -> None:
        dl = self._rule_hist
        dpg.delete_item(dl, children_only=True)
        top, bottom = 16, _HIST_H - 18
        slot = _HIST_W / 4
        peak = max(1, max(counts))
        text = tuple(self.theme.color("body"))[:3]
        for i, k in enumerate(counts):
            x0 = i * slot + 10
            x1 = (i + 1) * slot - 10
            h = (bottom - top) * k / peak
            rgb = self._bar_color(i)
            if k:
                dpg.draw_rectangle((x0, bottom - h), (x1, bottom),
                                   color=(*rgb, 255), fill=(*rgb, 255),
                                   parent=dl)
            dpg.draw_text((x0, bottom - h - 15), f"{k}", color=(*text, 255),
                          size=13, parent=dl)
            dpg.draw_text((x0, bottom + 3), _BAR_LABELS[i],
                          color=(*text, 255), size=13, parent=dl)
        dpg.draw_line((0, bottom), (_HIST_W, bottom), color=(*text, 120),
                      parent=dl)

    def _rule_bar_at(self, x: float):
        if not 0 <= x < _HIST_W:
            return None
        return int(x // (_HIST_W / 4))

    def _on_rule_hist_hover(self, *_args) -> None:
        x, _y = dpg.get_drawing_mouse_pos()
        self.rule_bar_hover(self._rule_bar_at(x))

    def _on_rule_hist_click(self, *_args) -> None:
        x, _y = dpg.get_drawing_mouse_pos()
        bar = self._rule_bar_at(x)
        if bar is not None:
            self.rule_bar_click(bar)

    def rule_bar_counties(self, bar: int) -> list[str]:
        names = (self.runner.county_names or []) if self.runner else []
        return sorted(names[c] if c < len(names) else str(c)
                      for c in self._rule_bins[bar])

    def rule_bar_hover(self, bar) -> None:
        """The tooltip lists the bar's counties."""
        if bar is None or bar == self._rule_bar_hover:
            return
        self._rule_bar_hover = bar
        names = self.rule_bar_counties(bar)
        label = ("meeting the rule" if bar == 0 else
                 f"with {_BAR_LABELS[bar]} violation"
                 f"{'' if bar == 1 else 's'}")
        shown = ", ".join(names[:40]) + (
            f", and {len(names) - 40} more" if len(names) > 40 else "")
        dpg.set_value(self._rule_hist_tip,
                      f"{len(names)} contested "
                      f"{'county' if len(names) == 1 else 'counties'} "
                      f"{label}" + (f": {shown}" if names else "."))

    def rule_bar_click(self, bar: int) -> None:
        """Turn on the County rule layer, showing only this bar's counties
        (all of them for the ideal bar, which has nothing to draw)."""
        counties = None if bar == 0 else set(self._rule_bins[bar])
        dpg.set_value(self._rule_overlay, True)
        if self.map_view is not None:
            self.map_view.rule_filter = counties
        self._on_rule_overlay_toggle()

    def _draw_rule_sparkline(self) -> None:
        h = self.state.history
        with self.state._lock:
            sig = (h.generation, h.n, self.state.rule_ramp_iter,
                   self.state.rule_lock_iter)
            if sig == self._rule_spark_sig:
                return
            self._rule_spark_sig = sig
            iters, cols = h.columns((RULE_V, RULE_LIMIT))
            ramp_at = self.state.rule_ramp_iter
            lock_at = self.state.rule_lock_iter
            total = self.state.max_iterations
        dl = self._rule_spark
        dpg.delete_item(dl, children_only=True)
        v = cols[RULE_V]
        ok = np.isfinite(v)
        if not ok.any():
            return
        lim = cols[RULE_LIMIT]
        x_end = float(max(total or 0, iters[-1], 1))
        finite = np.concatenate([v[ok], lim[np.isfinite(lim)]])
        y_top = max(1.0, float(finite.max()))
        pad = 4

        def pt(i, y):
            return (pad + (_SPARK_W - 2 * pad) * i / x_end,
                    _SPARK_H - pad - (_SPARK_H - 2 * pad) * y / y_top)

        line = tuple(self.theme.color("body"))[:3]
        muted = tuple(self.theme.color("muted"))[:3]
        pts = [pt(i, y) for i, y in zip(iters[ok], v[ok], strict=True)]
        if len(pts) > 1:
            dpg.draw_polyline(pts, color=(*line, 255), thickness=1.5,
                              parent=dl)
        # cap + slack, dashed, from Ramp start.
        okl = np.isfinite(lim)
        if ramp_at is not None:
            okl &= iters >= ramp_at
        lp = [pt(i, y) for i, y in zip(iters[okl], lim[okl], strict=True)]
        for a, b in zip(lp[::2], lp[1::2], strict=False):
            dpg.draw_line(a, b, color=(*EXCESS_BINS[1][2], 255),
                          thickness=1.0, parent=dl)
        if lock_at is not None and 0 < lock_at <= x_end:
            x, _ = pt(lock_at, 0)
            dpg.draw_line((x, pad), (x, _SPARK_H - pad),
                          color=(*muted, 255), parent=dl)
            dpg.draw_text((x + 2, pad), "Lock", color=(*muted, 255),
                          size=11, parent=dl)

    def _district_labels(self, assignment, n_districts) -> np.ndarray:
        """The number each district shows on the map (and in District Info)."""
        with self.state._lock:
            initial = self.state.initial_assignment
            label_map = self.state.district_label_map
        use_lm = label_map is not None and len(label_map) == n_districts
        stable = np.arange(n_districts)
        if initial is not None and len(initial) == len(assignment):
            from mosaic.gui.map_view import stable_color_mapping
            colors = stable_color_mapping(assignment, initial, n_districts)
            present, first = np.unique(assignment, return_index=True)
            stable[present] = colors[first]
        return (np.asarray(label_map)[stable] if use_lm else stable + 1).astype(int)

    def _on_rule_row(self, sender, _app_data, county) -> None:
        dpg.set_value(sender, False)
        self._zoom_map_to_county(int(county))

    def _on_rule_piece(self, sender, _app_data, district) -> None:
        dpg.set_value(sender, False)
        self._select_district(int(district))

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
            status = self.state.status
            phase = self.state.rule_phase
            cap = self.state.rule_cap
        if assignment is None or len(assignment) != len(r.county_array):
            return
        running = status in (AlgorithmStatus.RUNNING,
                             AlgorithmStatus.PARTITIONING)
        legal = self._rule_legal_variation()
        tol = self._rule_run_tolerance()
        sig = (id(assignment), iteration, n_districts, legal, tol)
        if not self._county_view_due((self._rule_view_iter, self._rule_view_sig),
                                     sig, running, iteration):
            return
        self._rule_view_sig = sig
        self._rule_view_iter = iteration

        n_districts = max(int(n_districts), int(assignment.max()) + 1)
        tally = self._county_tally_for(assignment, n_districts)
        if tally is None:
            return
        rows = tally.rule_rows()
        labels = self._district_labels(assignment, n_districts)
        names = r.county_names or []
        ideal = float(r.populations.sum()) / n_districts
        enforced = " Rule not enforced in this run."
        if phase:
            cap_text = "no cap" if cap is None else f"cap {cap}"
            enforced = (f" Phase {CR.PHASE_LABELS.get(phase, phase)}, "
                        f"{cap_text}.")
        dpg.set_value(
            self._rule_view_summary,
            (f"Total violations {tally.V} in {len(rows)} "
             f"{'county' if len(rows) == 1 else 'counties'} (current plan)."
             if rows else
             "Total violations 0: the current plan follows the county rule.")
            + enforced
            + f" Ideal district population {ideal:,.0f}; legal variation "
              f"+/-{legal * 100:.2f}% (classes and N); run tolerance "
              f"{tol * 100:.2f}%."
            + (" " + reach if (reach := self.rule_reach_text()) else ""))
        dpg.delete_item("county_rule_table", children_only=True, slot=1)
        for row in rows:
            c = row["county"]
            cells = {
                "name": names[c] if c < len(names) else str(c),
                "population": f"{row['population']:,.0f}",
                "ratio": f"{row['ratio']:.2f}",
                "class": row["class"],
                "need": str(row["need"]) if row["kind"] != CR.SMALL else "-",
                "inside": str(row["inside"]),
                "touching": str(row["touching"]),
                "crossing": str(row["crossing"]),
                "violations": str(row["violations"]),
            }
            with dpg.table_row(parent="county_rule_table"):
                for _, _, key in _RULE_COLS:
                    if key == "name":
                        dpg.add_selectable(label=cells[key], user_data=c,
                                           callback=self._on_rule_row)
                    elif key == "pieces":
                        with dpg.group():
                            for d, pop in row["pieces"]:
                                dpg.add_selectable(
                                    label=f"district {labels[d]} ({pop:,.0f})",
                                    user_data=d, callback=self._on_rule_piece)
                    else:
                        dpg.add_text(cells[key])

    # ── Export ────────────────────────────────────────────────────────────────

    def rule_table_rows(self, assignment) -> list[dict] | None:
        """The view's rows for ``assignment``, as plain values (district
        numbers as shown on the map); None without a County column."""
        r = self.runner
        if r is None or r.county_array is None or r.populations is None:
            return None
        if len(assignment) != len(r.county_array):
            return None
        n = max(int(self.state.get("num_districts")[0] or 0),
                int(assignment.max()) + 1)
        tally = self._county_tally_for(assignment, n)
        if tally is None:
            return None
        labels = self._district_labels(assignment, n)
        names = r.county_names or []
        out = []
        for row in tally.rule_rows():
            c = row["county"]
            out.append({
                "county": names[c] if c < len(names) else str(c),
                "population": round(row["population"]),
                "r": round(row["ratio"], 4),
                "class": row["class"],
                "entitled_or_n": (row["need"] if row["kind"] != CR.SMALL
                                  else ""),
                "inside": row["inside"], "touching": row["touching"],
                "crossing": row["crossing"],
                "violations": row["violations"],
                "pieces": "; ".join(f"district {labels[d]} ({pop:,.0f})"
                                    for d, pop in row["pieces"]),
            })
        return out
