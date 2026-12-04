"""Two-election trend: the Trend settings group and the Older / Newer /
Projected selectors.

Everything here is inert with one election loaded: the group and both
selectors stay hidden, and every reader falls back to the one election there
is. The arithmetic lives in ``mosaic.scoring.trend``; this is the half that
knows the widgets.
"""
from __future__ import annotations

import numpy as np

from mosaic.scoring import trend as TR

from ._common import dpg

_VIEW_ITEMS = [TR.VIEW_LABELS[v] for v in TR.VIEWS]
_LABEL_TO_VIEW = {label: view for view, label in TR.VIEW_LABELS.items()}
_DEFAULT_VIEW = "projected"


class TrendMixin:
    """Trend settings, their defaults per map, and what each display shows."""

    # ── Construction ──────────────────────────────────────────────────────────

    def _init_trend_state(self) -> None:
        # Which share the results fills (and the Partisanship chart beside
        # them) and the Win Chance chart show, with two elections loaded.
        self._trend_view_map: str = _DEFAULT_VIEW
        self._trend_view_win: str = _DEFAULT_VIEW
        # The half-life is typed as text (blank or "none" = no fade); this is
        # the last value that parsed, used while the box holds something else.
        self._trend_half_life_ok = TR.DEFAULT_HALF_LIFE
        # The elections the widgets' defaults were last set for.
        self._trend_sig = None

    def _build_trend_group(self) -> None:
        """The Trend group of Partisanship Settings. Hidden until two
        elections are loaded."""
        with dpg.group(tag="trend_group", show=False):
            dpg.add_spacer(height=8)
            self.theme.text("Trend", "heading")
            self._trend_note = self.theme.text("", "muted", wrap=440)
            self._trend_enabled = dpg.add_checkbox(
                label="Use trend projection", default_value=True,
                callback=self._on_trend_change,
            )
            self._tooltip(
                self._trend_enabled,
                "Score every partisan goal on each district's projected vote "
                "share instead of the newer election's.",
            )
            self._trend_target_year = dpg.add_input_int(
                label="Target year", default_value=0, width=120, step=1,
                min_value=0, min_clamped=True, max_value=9999, max_clamped=True,
                on_enter=True, callback=self._on_trend_change,
            )
            self._tooltip(
                self._trend_target_year,
                "The year the projection is for. Not earlier than the newer "
                "election.",
            )
            self._trend_half_life = dpg.add_input_text(
                label="Trend half-life (years)",
                default_value=TR.format_half_life(TR.DEFAULT_HALF_LIFE),
                width=120, callback=self._on_trend_half_life,
            )
            self._tooltip(
                self._trend_half_life,
                "How fast a district's trend fades. 0 uses the newer election "
                "as it stands. Blank or \"none\" continues the trend in a "
                "straight line.",
            )
            self._trend_statewide = dpg.add_input_double(
                label="Statewide Dem share (target year)", default_value=0.0,
                width=120, step=0.005, format="%.4f",
                min_value=0.0, max_value=1.0, min_clamped=True, max_clamped=True,
                on_enter=True, callback=self._on_trend_change,
            )
            self._tooltip(
                self._trend_statewide,
                "The statewide two-party Democratic share assumed for the "
                "target year. Districts keep their lean relative to it.",
            )
            dpg.add_separator()

    def _build_trend_selector(self, attr: str, callback, tip: str) -> None:
        """One Older / Newer / Projected combo, hidden until it applies."""
        combo = dpg.add_combo(
            items=_VIEW_ITEMS, default_value=TR.VIEW_LABELS[_DEFAULT_VIEW],
            width=104, show=False, callback=callback)
        setattr(self, attr, combo)
        self._tooltip(combo, tip)

    # ── Reading the widgets ───────────────────────────────────────────────────

    def _trend_half_life_value(self):
        """The half-life the box holds, or the last valid one while it is
        mid-edit."""
        try:
            value = TR.parse_half_life(dpg.get_value(self._trend_half_life))
        except ValueError:
            return self._trend_half_life_ok
        self._trend_half_life_ok = value
        return value

    def _trend_settings(self) -> dict:
        """The Trend group as ScoreConfig fields. 0 in a box means "this
        map's default", which ScoreConfig spells None."""
        return {
            "trend_enabled": bool(dpg.get_value(self._trend_enabled)),
            "trend_target_year": int(dpg.get_value(self._trend_target_year)) or None,
            "trend_half_life": self._trend_half_life_value(),
            "trend_statewide_share":
                float(dpg.get_value(self._trend_statewide)) or None,
        }

    def _trend_now(self):
        """Projection constants for the settings on screen, or None unless two
        dated elections are loaded."""
        r = self.runner
        if r is None or r.election_roles() is None:
            return None
        s = self._trend_settings()
        return TR.resolve_trend(
            r.election_arrays, r.election_years,
            target_year=s["trend_target_year"],
            half_life=s["trend_half_life"],
            target_share=s["trend_statewide_share"])

    def _trend_scored(self) -> bool:
        """Are the scores using the projection right now?"""
        return (self.runner is not None
                and self.runner.election_roles() is not None
                and bool(dpg.get_value(self._trend_enabled)))

    # ── Per-map defaults and visibility ───────────────────────────────────────

    def _sync_trend_widgets(self) -> None:
        """Show the Trend controls for a two-election map and set the
        defaults that depend on the map. Cheap; acts only when the loaded
        elections change."""
        r = self.runner
        arrays = r.election_arrays if r is not None else []
        sig = (tuple(id(a) for pair in arrays for a in pair),
               tuple(r.election_years) if r is not None else ())
        if sig == self._trend_sig:
            return
        self._trend_sig = sig
        two = r is not None and r.election_roles() is not None
        dpg.configure_item("trend_group", show=two)
        for combo in (self._trend_map_combo, self._trend_win_combo):
            dpg.configure_item(combo, show=two)
            dpg.set_value(combo, TR.VIEW_LABELS[_DEFAULT_VIEW])
        self._trend_view_map = self._trend_view_win = _DEFAULT_VIEW
        # Target year and statewide share belong to the map: a new map gets
        # its own defaults, and a one-election map gets "default" (0).
        dpg.set_value(self._trend_target_year, 0)
        dpg.set_value(self._trend_statewide, 0.0)
        self._fill_trend_defaults()

    def _fill_trend_defaults(self) -> None:
        """Replace "default" (0) with this map's numbers, and keep the target
        year from preceding the newer election."""
        base = self._trend_base()
        if base is None:
            dpg.set_value(self._trend_note, "")
            return
        year = int(dpg.get_value(self._trend_target_year))
        if year <= 0:
            year = base.year_new + TR.DEFAULT_YEARS_AHEAD
        dpg.set_value(self._trend_target_year, max(year, base.year_new))
        if float(dpg.get_value(self._trend_statewide)) <= 0.0:
            dpg.set_value(self._trend_statewide,
                          round(0.5 * (base.v_old + base.v_new), 4))
        dpg.set_value(
            self._trend_note,
            f"Statewide Dem share: {base.v_old * 100:.2f}% in {base.year_old}, "
            f"{base.v_new * 100:.2f}% in {base.year_new}.")

    def _trend_base(self):
        """The two elections' years and statewide shares, settings aside."""
        r = self.runner
        if r is None or r.election_roles() is None:
            return None
        return TR.resolve_trend(r.election_arrays, r.election_years)

    def _apply_trend_preset(self, trend: dict) -> None:
        """Put a preset's ``[trend]`` section on the widgets. The plain values
        are already set by the generic preset loop; this adds the half-life,
        which is text, and resolves the "default" markers for this map."""
        half_life = trend["half_life"] if trend["fade"] else None
        self._trend_half_life_ok = half_life
        dpg.set_value(self._trend_half_life, TR.format_half_life(half_life))
        self._fill_trend_defaults()
        self._apply_trend_view()

    def _trend_preset_values(self) -> dict:
        """The half-life as a preset stores it."""
        half_life = self._trend_half_life_value()
        return {"fade": half_life is not None,
                "half_life": float(TR.DEFAULT_HALF_LIFE if half_life is None
                                   else half_life)}

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_trend_change(self, *_args) -> None:
        self._fill_trend_defaults()
        self._apply_trend_view()

    def _on_trend_half_life(self, *_args) -> None:
        # Only a value that parses moves the displays; the box is left as
        # typed so a half-entered number is not rewritten under the cursor.
        self._trend_half_life_value()
        self._apply_trend_view()

    def _on_trend_map_view(self, *_args) -> None:
        self._trend_view_map = _LABEL_TO_VIEW.get(
            dpg.get_value(self._trend_map_combo), _DEFAULT_VIEW)
        self._apply_trend_view()

    def _on_trend_win_view(self, *_args) -> None:
        self._trend_view_win = _LABEL_TO_VIEW.get(
            dpg.get_value(self._trend_win_combo), _DEFAULT_VIEW)

    # ── What the displays read ────────────────────────────────────────────────

    def _map_partisan_source(self):
        """(dem, gop, trend) for the map's results fills under the selector:
        the votes to tally, and the projection to apply on top (or None)."""
        r = self.runner
        if r is None or not r.election_arrays:
            return None, None, None
        if r.election_roles() is None:
            return (*r.primary_election(), None)
        view = self._trend_view_map
        dem, gop = r.election_named("older" if view == "older" else "newer")
        return dem, gop, (self._trend_now() if view == "projected" else None)

    def _apply_trend_view(self) -> None:
        """Point the map at the selected election or projection and repaint."""
        mv = self.map_view
        r = self.runner
        if mv is None or r is None or r.election_roles() is None:
            return
        if mv._dem_votes is None:
            return                          # not loaded yet; load reads the view
        dem, gop, trend = self._map_partisan_source()
        mv._dem_votes, mv._gop_votes, mv.partisan_trend = dem, gop, trend
        if mv.partisan_overlay or mv.district_partisan_overlay:
            self._rerender_map()

    def _view_shares(self, view: str, assignment: np.ndarray, n_districts: int):
        """District two-party Dem shares for one view, or None without
        election data for this plan. One election: that election, whatever
        the view."""
        r = self.runner
        if (r is None or not r.election_arrays
                or len(r.election_arrays[0][0]) != len(assignment)):
            return None
        trend = self._trend_now() if view == "projected" else None
        if trend is not None:
            return TR.district_trend(
                assignment, n_districts, trend)["share_projected"]
        dem, gop = r.election_named("older" if view == "older" else "newer")
        dem_d = np.bincount(assignment, weights=dem.astype(np.float64),
                            minlength=n_districts)
        gop_d = np.bincount(assignment, weights=gop.astype(np.float64),
                            minlength=n_districts)
        tot_d = dem_d + gop_d
        return np.where(tot_d > 0, dem_d / tot_d, 0.5)
