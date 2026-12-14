"""Rules menu: rule sets, their dialogs and the Rule compliance card.

A rule set (mosaic.rules) is a named package of map-wide rules. Each Rules
menu item opens a dialog in three sections:

* Geography test -- what the loaded map allows for this many districts at
  the rule set's tolerance, and a probe of how far the run's own moves shift
  the scores. It runs when the dialog opens, on a worker thread, and is
  cached per shapefile, district count and tolerance (in memory and in
  ``cache/rules_geography.json``); Re-run measures again.
* Guided settings -- computed from the test (mosaic.rules.guided). Every value
  can be changed; weights read on the Goals panel's ladder (Off to Dominant)
  with the number under the word.
* Apply -- puts the settings on the widgets, makes the rule set the active
  one, adds the Rule compliance card, and writes everything to
  ``presets/rules_<key>_<shapefile>.toml`` so it can be applied again.

One rule set is active at a time. Rules > Clear rule set turns it off: the
rule's own switch goes off and the card goes away; the other scores stay as
they are. The Texas House county rule's own controls, formerly in Annealing
Settings, live in its dialog, and the rule is on exactly when its rule set
is active.

The Rule compliance card shows every rule passing or failing for the plan on
screen -- the run's own check while one is in flight, a fresh one otherwise
-- and the best plan that passes them all, with its own revert and save.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np

from mosaic import goals as G
from mosaic.gui.state import AlgorithmStatus
from mosaic.paths import cache_dir, output_dir, presets_dir
from mosaic.rules import HOUSE, NONE, RULE_SETS, WASSERMAN, RuleSetRun
from mosaic.rules import geography as GEO
from mosaic.rules import guided as GU
from mosaic.rules import probe as PR

from ._common import dpg, log

_GEO_FILE = "rules_geography.json"   # in cache_dir(), beside the calibration
_GEO_MAX = 24                        # entries kept; the oldest are dropped
_DLG_W, _DLG_H = 720, 640
_WRAP = _DLG_W - 60
_LADDER_ITEMS = tuple(name for name, _x in G.LADDER)
_CUSTOM = "Custom"
_COMPLIANCE_EVERY = 0.4              # seconds between checks of an idle plan
_PROBE_SEED = 1                      # the probe's plan and moves are seeded
_COUNTY_COLS = (("County", 140), ("Population", 92), ("P / I", 58),
                ("Whole", 52), ("Leftover", 84), ("Flags", 200))
# Scores Total Perimeter replaces, offered for switching off on Apply:
# (preset section, label, checked by default).
_GEO_OFF = (("cut_edges", "Cut Edges", True),
            ("holistic_compactness", "Compactness", True),
            ("polsby_popper", "Polsby-Popper", True),
            ("reock", "Reock", True),
            ("county_splits", "Classic Splitting", True))


def _pct(x: float) -> str:
    return f"{x * 100:.2f}".rstrip("0").rstrip(".") + "%"


class RulesMixin:
    """The Rules menu, its two dialogs and the Rule compliance card."""

    # ── State ────────────────────────────────────────────────────────────────

    def _init_rules_state(self) -> None:
        from mosaic.presets import default_preset
        self._rules_active = NONE
        # The rule_set preset section as Apply (or a preset) last set it.
        self._rules_settings: dict = default_preset()["rule_set"]
        self._rules_tests: dict = {}         # cache hash -> GeographyTest
        self._rules_shown: dict = {}         # rule set -> hash on screen
        self._rules_results: SimpleQueue = SimpleQueue()
        self._rules_thread = None
        self._rules_cancel = threading.Event()
        self._rules_running = None           # (rule set, hash) being tested
        self._rules_request = None           # (rule set, force) once free
        self._rules_forced = False           # the running test was a Re-run
        self._rules_w: dict = {WASSERMAN: {}, HOUSE: {}}
        self._rules_p95 = 1.0                # the shown probe's, for the dialog
        self._rules_test_now = None          # Wasserman test the guide follows
        self._rules_preset_folder = None     # tests point this elsewhere
        self._rules_last_preset = ""
        self._compliance_ev = None           # (signature, evaluator)
        self._compliance_at = 0.0
        self._compliance_sig = None
        self._compliance_card_sig = None
        self._compliance_idle = None         # report for a plan on screen

    # ── Menu ─────────────────────────────────────────────────────────────────

    def _build_rules_menu(self) -> None:
        """The Rules menu, between Configuration and Appearance."""
        with dpg.menu(label="Rules", tag="menu_rules"):
            for key in (WASSERMAN, HOUSE):
                item = dpg.add_menu_item(label=RULE_SETS[key].menu_label,
                                         user_data=key,
                                         callback=self._on_rules_menu)
                self._tooltip(item, (
                    "Rule 1 whole units; rule 2 a hard population limit; "
                    "rule 3 whole districts in big counties; rule 4 at most "
                    "k - 1 county splits; rule 5 no city or town split more "
                    "than its size needs (with a sub-unit column from "
                    "Shapefile Setup). Among plans that meet them, the least "
                    "total perimeter."
                    if key == WASSERMAN else
                    "A small county stays in one district; a large county "
                    "holds whole districts with at most one district crossing "
                    "its line. Formerly in Annealing Settings."))
            dpg.add_separator()
            self._rules_active_item = dpg.add_menu_item(
                label="Active rule set: none", enabled=False)
            self._rules_clear_item = dpg.add_menu_item(
                label="Clear rule set", enabled=False,
                callback=self._on_clear_rule_set)
            self._tooltip(self._rules_clear_item,
                          "Turn the active rule set off. Its own score goes "
                          "off; every other setting stays as it is.")

    def _on_rules_menu(self, _sender, _value, key) -> None:
        self._open_rules_dialog(key)

    def _sync_rules_menu(self) -> None:
        item = getattr(self, "_rules_active_item", 0)
        if not item or not dpg.does_item_exist(item):
            return
        label = ("Active rule set: none" if self._rules_active == NONE else
                 f"Active rule set: {RULE_SETS[self._rules_active].title}")
        if dpg.get_item_label(item) != label:
            dpg.configure_item(item, label=label)
        dpg.configure_item(self._rules_clear_item,
                           enabled=self._rules_active != NONE)

    # ── Dialogs ──────────────────────────────────────────────────────────────

    def _build_rules_dialogs(self) -> None:
        for key in (WASSERMAN, HOUSE):
            self._build_rules_dialog(key)

    def _build_rules_dialog(self, key: str) -> None:
        info = RULE_SETS[key]
        tag = f"popup_rules_{key}"
        w = self._rules_w[key]
        with self._dialog(
                info.title, tag, (_DLG_W, _DLG_H), show=False, autosize=False,
                secondary=("Close", lambda: self._close_rules_dialog(key))):
            with dpg.child_window(height=-48, border=False):
                self._build_rules_test_section(key, w)
                dpg.add_spacer(height=8)
                dpg.add_separator()
                dpg.add_spacer(height=4)
                self.theme.text("2. Guided settings", "heading")
                if key == WASSERMAN:
                    self._build_wasserman_guided(w)
                else:
                    self._build_house_guided(w)
                dpg.add_spacer(height=8)
                dpg.add_separator()
                dpg.add_spacer(height=4)
                self._build_rules_apply_section(key, w)

    def _build_rules_test_section(self, key: str, w: dict) -> None:
        self.theme.text("1. Geography test", "heading")
        with dpg.group(horizontal=True):
            w["status"] = self.theme.text("Not run yet.", "muted")
            w["rerun"] = dpg.add_button(label="Re-run", user_data=key,
                                        callback=self._on_rules_rerun)
            self._tooltip(w["rerun"], (
                "Measure again, at the tolerance under Guided settings."
                if key == WASSERMAN else
                "Measure again, at the run's population tolerance and the "
                "legal variation below."))
        w["summary"] = dpg.add_text("", wrap=_WRAP)
        w["granularity"] = self.theme.text("", "muted", wrap=_WRAP)
        w["statewide"] = dpg.add_text("", wrap=_WRAP)
        w["feasibility"] = self.theme.text("", "subheading", wrap=_WRAP)
        dpg.add_spacer(height=4)
        with dpg.table(tag=f"rules_{key}_table", header_row=True,
                       borders_innerH=True, row_background=True,
                       policy=dpg.mvTable_SizingFixedFit, scrollY=True,
                       height=170, width=-1):
            for label, width in _COUNTY_COLS:
                dpg.add_table_column(label=label, width_fixed=True,
                                     init_width_or_weight=width)
        self.theme.text(
            "Whole: floor(P / I), the whole districts rule 3 requires. Exact "
            "fit: no whole number of districts fits the county at this "
            "tolerance. Link: the only geographic link between counties, "
            "where rule 3 may be waived. Leftover short: with any one "
            "neighbour's leftover still short of a district.",
            "muted", wrap=_WRAP)
        dpg.add_spacer(height=4)
        self.theme.text("Move-scale probe", "subheading")
        w["probe"] = self.theme.text("No probe yet.", "muted", wrap=_WRAP)

    def _build_wasserman_guided(self, w: dict) -> None:
        self.theme.text(
            "Suggested from the test. Change any value before Apply; a "
            "weight's word follows its number.", "muted", wrap=_WRAP)
        cb = self._on_rules_edit
        with dpg.table(header_row=False, policy=dpg.mvTable_SizingFixedFit):
            dpg.add_table_column(width_fixed=True, init_width_or_weight=190)
            dpg.add_table_column(width_fixed=True, init_width_or_weight=480)

            with dpg.table_row():
                dpg.add_text("Population tolerance")
                with dpg.group():
                    with dpg.group(horizontal=True):
                        w["tol"] = dpg.add_input_double(
                            default_value=0.1, min_value=0.1, max_value=10.0,
                            min_clamped=True, max_clamped=True, step=0,
                            format="%.2f", width=70, callback=cb)
                        self.theme.text("% hard limit (rule 2)", "muted")
                    w["staged"] = dpg.add_checkbox(
                        label="Staged start", callback=cb)
                    self._tooltip(w["staged"], (
                        "Begin looser and let the Tolerance Ratchet tighten "
                        "the limit to the rule's on a schedule. Districts "
                        "still outside the limit then cost what a county "
                        "rule violation does."))
                    with dpg.group(horizontal=True, indent=24):
                        dpg.add_text("begin at")
                        w["staged_tol"] = dpg.add_input_double(
                            default_value=0.5, min_value=0.1, max_value=10.0,
                            min_clamped=True, max_clamped=True, step=0,
                            format="%.2f", width=60, callback=cb)
                        dpg.add_text("%, reach the limit by")
                        w["staged_reach"] = dpg.add_input_int(
                            default_value=70, min_value=5, max_value=100,
                            min_clamped=True, max_clamped=True, step=0,
                            width=46, callback=cb)
                        dpg.add_text("% of the run")
                    w["staged_note"] = self.theme.text("", "muted", wrap=470)

            with dpg.table_row():
                dpg.add_text("Total Perimeter")
                with dpg.group():
                    w["tp_word"] = dpg.add_combo(
                        list(_LADDER_ITEMS), default_value="Very strong",
                        width=140, user_data="tp", callback=self._on_rules_word)
                    with dpg.group(horizontal=True):
                        w["tp_weight"] = dpg.add_input_int(
                            default_value=28, min_value=0, min_clamped=True,
                            step=0, width=70, user_data="tp_weight",
                            callback=self._on_rules_number)
                        self.theme.text("weight: the objective", "muted")

            with dpg.table_row():
                dpg.add_text("Wasserman rules")
                with dpg.group():
                    w["wass_word"] = dpg.add_combo(
                        list(_LADDER_ITEMS), default_value="Dominant",
                        width=140, user_data="wass",
                        callback=self._on_rules_word)
                    with dpg.group(horizontal=True):
                        dpg.add_text("one violation =")
                        w["dominance"] = dpg.add_input_double(
                            default_value=5.0, min_value=0.0, min_clamped=True,
                            step=0, format="%.2f", width=60,
                            user_data="dominance",
                            callback=self._on_rules_number)
                        dpg.add_text("x the 95th-percentile perimeter move")
                    with dpg.group(horizontal=True):
                        w["wass_weight"] = dpg.add_input_int(
                            default_value=1, min_value=0, min_clamped=True,
                            step=0, width=70, user_data="wass_weight",
                            callback=self._on_rules_number)
                        self.theme.text("weight on excess splits and on the "
                                        "rule 3 shortfall", "muted")
                    w["wass_note"] = self.theme.text("", "muted", wrap=470)
                    w["ramp"] = dpg.add_checkbox(
                        label="Ramp", default_value=True, callback=cb)
                    self._tooltip(w["ramp"], (
                        "The House rule's way of applying a rule delicately: "
                        "early on the chain weighs the Wasserman score at a "
                        "share of its weight, growing to all of it, so the "
                        "search is not frozen before it has moved. The plan's "
                        "own score always uses the full weight."))
                    with dpg.group(horizontal=True, indent=24):
                        dpg.add_text("from")
                        w["ramp_start"] = dpg.add_input_int(
                            default_value=20, min_value=1, max_value=100,
                            min_clamped=True, max_clamped=True, step=0,
                            width=46, callback=cb)
                        dpg.add_text("% of the weight to all of it over the "
                                     "first")
                        w["ramp_end"] = dpg.add_input_int(
                            default_value=40, min_value=1, max_value=100,
                            min_clamped=True, max_clamped=True, step=0,
                            width=46, callback=cb)
                        dpg.add_text("% of the run")

            with dpg.table_row(show=False) as w["sub_row"]:
                dpg.add_text("Rule 5 (sub-units)")
                with dpg.group():
                    w["sub_col_note"] = self.theme.text("", "muted", wrap=470)
                    with dpg.group(horizontal=True):
                        w["sub_weight"] = dpg.add_input_double(
                            default_value=0.33, min_value=0.0,
                            min_clamped=True, step=0, format="%.2f",
                            width=70, user_data="sub_weight",
                            callback=self._on_rules_number)
                        self.theme.text("weight on sub-unit excess, its own "
                                        "term", "muted")
                    with dpg.group(horizontal=True):
                        dpg.add_text("compliant at an excess of at most")
                        w["rule5_allowed"] = dpg.add_input_int(
                            default_value=0, min_value=0, min_clamped=True,
                            step=0, width=60, callback=cb)
                    self._tooltip(w["rule5_allowed"], (
                        "Rule 5 asks that a city not be split more than "
                        "necessary, which is a judgement. The best compliant "
                        "plan may have at most this much excess: districts "
                        "touching a city's part of a county beyond the "
                        "fewest its population needs."))
                    w["sub_note"] = self.theme.text("", "muted", wrap=470)

            with dpg.table_row():
                dpg.add_text("Population Deviation")
                with dpg.group():
                    w["popdev_word"] = dpg.add_combo(
                        list(_LADDER_ITEMS), default_value="Off", width=140,
                        user_data="popdev", callback=self._on_rules_word)
                    with dpg.group(horizontal=True):
                        w["popdev_weight"] = dpg.add_input_double(
                            default_value=0.0, min_value=0.0, min_clamped=True,
                            step=0, format="%.1f", width=70,
                            user_data="popdev_weight",
                            callback=self._on_rules_number)
                        self.theme.text("weight: the hard limit does the work",
                                        "muted")

            with dpg.table_row():
                dpg.add_text("Turn off")
                with dpg.group():
                    # Two lines: five checkboxes do not fit the column on one.
                    for line in (_GEO_OFF[:3], _GEO_OFF[3:]):
                        with dpg.group(horizontal=True):
                            for sec, label, on in line:
                                w[f"off_{sec}"] = dpg.add_checkbox(
                                    label=label, default_value=on)
                    self._tooltip(w["off_county_splits"],
                                  "The Wasserman rules replace Classic "
                                  "Splitting's own county count.")

            with dpg.table_row():
                dpg.add_text("County-Edge Bias")
                with dpg.group():
                    with dpg.group(horizontal=True):
                        w["bias"] = dpg.add_input_int(
                            default_value=5, min_value=1, max_value=20,
                            min_clamped=True, max_clamped=True, step=0,
                            width=70, callback=cb)
                        self.theme.text("x on edges inside a county", "muted")
                    w["bias_note"] = self.theme.text("", "muted", wrap=470)

            with dpg.table_row(show=False) as w["sub_bias_row"]:
                dpg.add_text("Sub-unit-edge bias")
                with dpg.group():
                    with dpg.group(horizontal=True):
                        w["sub_bias"] = dpg.add_input_int(
                            default_value=1, min_value=1, max_value=20,
                            min_clamped=True, max_clamped=True, step=0,
                            width=70, callback=cb)
                        self.theme.text("x on edges inside a sub-unit",
                                        "muted")
                    self._tooltip(w["sub_bias"], (
                        "Works like County-Edge Bias: an edge crossing a city "
                        "or town line joins the proposal tree's early pool "
                        "with probability 1/B and is picked less often for "
                        "flips. 1 is off."))
                    w["sub_bias_note"] = self.theme.text("", "muted", wrap=470)

            with dpg.table_row():
                dpg.add_text("Iterations")
                with dpg.group():
                    w["iters"] = dpg.add_input_int(
                        default_value=20_000, min_value=100,
                        max_value=GU.ITER_MAX, min_clamped=True,
                        max_clamped=True, step=0, width=90, callback=cb)
                    w["iters_note"] = self.theme.text("", "muted", wrap=470)

            with dpg.table_row():
                dpg.add_text("Initial temperature")
                with dpg.group():
                    with dpg.group(horizontal=True):
                        w["temp"] = dpg.add_input_double(
                            default_value=1.0, min_value=0.001,
                            min_clamped=True, step=0, format="%.3f",
                            width=90, callback=cb)
                        self.theme.text("fixed, Guided cooling", "muted")
                    w["temp_note"] = self.theme.text("", "muted", wrap=470)

        w["compliant"] = dpg.add_checkbox(
            label="Compliant starting plan", default_value=True, callback=cb)
        self._tooltip(w["compliant"], (
            "Before the usual build, carve each county's floor(P / I) whole "
            "districts inside it with the same randomized-tree cut, leaving "
            "its leftover on the county line, then build the rest of the "
            "map. Used when the run has no starting plan of its own."))
        w["recal"] = dpg.add_checkbox(
            label="Recalibrate Goals to this map", default_value=True)
        self._tooltip(w["recal"], "The same as Calibrate to this map in the "
                                  "Goals panel, started by Apply.")

    def _build_house_guided(self, w: dict) -> None:
        self.theme.text(
            "The county rule's own settings, moved here from Annealing "
            "Settings. Free until Ramp start; during Ramp violations cost "
            "more and the count may not rise far above its lowest; from Lock "
            "on it may not rise at all.", "muted", wrap=_WRAP)
        dpg.add_spacer(height=4)
        self._build_county_rule_group()
        dpg.add_spacer(height=4)
        w["compliant"] = dpg.add_checkbox(
            label="Compliant starting plan", default_value=False,
            callback=self._on_rules_edit)
        self._tooltip(w["compliant"], (
            "Carve each county's floor(P / I) whole districts inside it "
            "before the usual build. The House rule's exact fit counties may "
            "need one more or one fewer, so this is off by default."))

    def _build_rules_apply_section(self, key: str, w: dict) -> None:
        self.theme.text("3. Apply", "heading")
        w["apply_note"] = self.theme.text("", "muted", wrap=_WRAP)
        with dpg.group(horizontal=True):
            w["apply"] = dpg.add_button(label="Apply", width=110,
                                        user_data=key,
                                        callback=self._on_rules_apply)
            dpg.bind_item_theme(w["apply"], self.theme.nudge_theme)
            w["applied"] = self.theme.text("", "muted", wrap=_WRAP - 130)

    def _open_rules_dialog(self, key: str) -> None:
        if self._queue_session_action(self._open_rules_dialog, key):
            return
        tag = f"popup_rules_{key}"
        dpg.configure_item(tag, show=True, pos=self._dialog_pos(_DLG_W, _DLG_H))
        dpg.focus_item(tag)
        self._rules_fill_columns()
        self._rules_refresh_notes(key)
        self._start_rules_test(key)

    def _close_rules_dialog(self, key: str) -> None:
        dpg.configure_item(f"popup_rules_{key}", show=False)

    def _rules_has_subunits(self) -> bool:
        r = self.runner
        return r is not None and getattr(r, "subunit_array", None) is not None

    def _rules_fill_columns(self) -> None:
        """Rule 5's rows show only with a sub-unit column, which is chosen in
        Shapefile Setup; the dialog names it."""
        w = self._rules_w[WASSERMAN]
        if not w.get("sub_row"):
            return
        on = self._rules_has_subunits()
        for tag in ("sub_row", "sub_bias_row"):
            dpg.configure_item(w[tag], show=on)
        cfg = self._loaded_config
        col = getattr(cfg, "subunit_col", None) if cfg is not None else None
        name = getattr(cfg, "subunit_name_col", None) if cfg is not None else None
        n = len(self.runner.subunit_names or []) if on else 0
        dpg.set_value(w["sub_col_note"], (
            f"Sub-units: column '{col}', {n:,} sub-units"
            + (f", named by '{name}'" if name else "")
            + " (chosen in Shapefile Setup)." if on else ""))

    # ── The geography test ───────────────────────────────────────────────────

    def _rules_test_tolerance(self, key: str) -> float:
        if key == WASSERMAN:
            return float(dpg.get_value(self._rules_w[WASSERMAN]["tol"])) / 100.0
        return float(dpg.get_value(self._tolerance)) / 100.0

    def _rules_legal(self) -> float:
        return float(dpg.get_value(self._rule_legal)) / 100.0

    def _rules_cache_key(self, key: str, tol: float) -> tuple | None:
        """What the test depends on: the file, the district count, the
        tolerance and the columns -- and, for the House rule, its legal
        variation, which sets its classes. None before a map is loaded."""
        r = self.runner
        if r is None or r.gdf is None or not self.state.shapefile_path:
            return None
        path = str(self.state.shapefile_path)
        try:
            mtime = Path(path).stat().st_mtime_ns
        except OSError:
            mtime = 0
        cfg = self._loaded_config
        cols = (cfg.pop_col, cfg.county_col) if cfg is not None else ()
        # Sub-units only when chosen, so a map without them keeps its key.
        if cfg is not None and getattr(cfg, "subunit_col", None):
            cols = (*cols, cfg.subunit_col, cfg.subunit_name_col)
        extra = (round(self._rules_legal(), 6),) if key == HOUSE else ()
        return (key, path, mtime, int(dpg.get_value(self._num_districts)),
                round(float(tol), 6), cols, *extra)

    @staticmethod
    def _rules_hash(ckey: tuple) -> str:
        text = json.dumps(ckey, default=str, sort_keys=True)
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

    def _rules_busy(self) -> bool:
        t = self._rules_thread
        return t is not None and t.is_alive()

    def _rules_blocked(self) -> str:
        """Why no test can run now, or ""."""
        if self.runner is None or self.runner.gdf is None:
            return "Open a map to test its geography."
        if self.runner.graph_ctx is None or self.runner.populations is None:
            return "The map is still loading."
        if int(dpg.get_value(self._num_districts)) < 2:
            return "Choose at least two districts."
        return ""

    def _rules_probe_blocked(self) -> str:
        """Why the probe cannot run now, or "": it draws moves with the
        run's own machinery, which a run or a batch is using."""
        if self._ensemble_active:
            return "Batch Runs are using the map; the probe waits for them."
        if self.state.status in (AlgorithmStatus.RUNNING,
                                 AlgorithmStatus.PAUSED,
                                 AlgorithmStatus.PARTITIONING):
            return "Stop the run, then Re-run to probe moves."
        return ""

    def _on_rules_rerun(self, _sender, _value, key) -> None:
        self._start_rules_test(key, force=True)

    def _start_rules_test(self, key: str, force: bool = False) -> None:
        """Show the cached test, or measure on a worker thread."""
        if self._queue_session_action(self._start_rules_test, key, force):
            return
        blocked = self._rules_blocked()
        if blocked:
            self._rules_set_status(key, blocked, "warning")
            return
        tol = self._rules_test_tolerance(key)
        ckey = self._rules_cache_key(key, tol)
        if ckey is None:
            return
        digest = self._rules_hash(ckey)
        if not force:
            test = self._rules_tests.get(digest) or self._load_rules_test(digest)
            if test is not None:
                self._rules_tests[digest] = test
                self._install_rules_test(key, test, "Cached result.",
                                         suggest=self._rules_active != key)
                return
        if self._rules_busy():
            if self._rules_running == (key, digest) and not force:
                return
            # One measurement at a time: this one starts when that one ends.
            self._rules_request = (key, force)
            self._rules_cancel.set()
            return
        self._launch_rules_test(key, tol, ckey, digest, force)

    def _launch_rules_test(self, key: str, tol: float, ckey: tuple,
                           digest: str, force: bool = False) -> None:
        r = self.runner
        k = int(ckey[3])
        pops = r.populations
        cids = r.county_array
        names = list(r.county_names or [])
        ctx = r.graph_ctx
        graph = r.graph
        perimeter = r.perimeter_data
        near_fit = self._rules_legal() if key == HOUSE else GEO.NEAR_FIT_VARIATION
        probe_block = self._rules_probe_blocked()
        start_plan, start_name = self._rules_probe_start(k)
        bias = (float(dpg.get_value(self._county_bias))
                if dpg.get_value(self._county_bias_enabled) else 1.0)
        n3 = dpg.get_value(self._n3_pct) / 100.0
        flips = bool(dpg.get_value(self._flip_enabled))
        flip_mid = dpg.get_value(self._flip_midpoint) / 100.0
        carve = bool(dpg.get_value(self._rules_w[key]["compliant"]))
        sub_ids = (getattr(r, "subunit_array", None) if key == WASSERMAN
                   else None)
        sub_names = list(getattr(r, "subunit_names", None) or [])
        sub_bias = (float(dpg.get_value(self._rules_w[WASSERMAN]["sub_bias"]))
                    if sub_ids is not None else 1.0)
        legal = self._rules_legal()
        cancel = self._rules_cancel
        cancel.clear()
        results = self._rules_results
        self._rules_running = (key, digest)
        self._rules_forced = force
        self._rules_set_status(key, "Testing the geography...", "muted")

        def work() -> None:
            from mosaic.recom.partition import (
                create_compliant_partition,
                create_initial_partition,
            )
            rng = np.random.get_state()
            try:
                test = GEO.geography_test(
                    pops, cids, k, tol, edge_u=ctx.edge_u, edge_v=ctx.edge_v,
                    real_edge_mask=ctx.real_edge_mask, county_names=names,
                    rule_set=key, near_fit=near_fit, key=digest,
                    subunit_ids=sub_ids, subunit_names=sub_names)
                results.put(("test", key, digest, test, ""))
                if probe_block:
                    results.put(("done", key, digest, test, probe_block))
                    return
                # Coarse units: the staged start's looser band, where the
                # early run makes its moves.
                probe_tol = (GU.STAGED_TOLERANCE
                             if key == WASSERMAN and test.granularity_warning
                             and tol < GU.STAGED_TOLERANCE else tol)
                plan, start = start_plan, start_name
                if plan is None:
                    results.put(("progress", key, digest,
                                 "Building a plan to probe from...", ""))
                    built = None
                    if carve and cids is not None:
                        try:
                            built = create_compliant_partition(
                                graph, pops, k, probe_tol, cids,
                                seed=_PROBE_SEED, should_cancel=cancel.is_set)
                        except RuntimeError:
                            built = None
                        if built is None and cancel.is_set():
                            results.put(("cancelled", key, digest, test, ""))
                            return
                    if built:
                        plan, start = built.assignment, "compliant starting plan"
                    else:
                        plan = create_initial_partition(
                            graph, pops, k, probe_tol, seed=_PROBE_SEED,
                            should_cancel=cancel.is_set)
                        start = "fresh starting plan"
                    if plan is None:
                        results.put(("cancelled", key, digest, test, ""))
                        return
                viol = PR.violation_counter(key, cids, pops, k, test.ideal,
                                            legal)
                subs = PR.subunit_counter(sub_ids, pops, k, test.ideal, tol,
                                          county_ids=cids)
                probe = PR.run_probe(
                    ctx, plan, pops, k, probe_tol, violations=viol,
                    subunits=subs, subunit_array=sub_ids,
                    subunit_bias=sub_bias,
                    perimeter_data=perimeter, county_ids=cids,
                    county_bias=bias, n3_probability=n3, flip_enabled=flips,
                    flip_midpoint=flip_mid, seed=_PROBE_SEED,
                    start=f"{start} at {_pct(probe_tol)}",
                    should_cancel=cancel.is_set,
                    on_progress=lambda n, total: results.put(
                        ("progress", key, digest,
                         f"Probing moves: {n} of {total}...", "")))
                if cancel.is_set():
                    results.put(("cancelled", key, digest, test, ""))
                    return
                results.put(("done", key, digest, test.with_probe(probe), ""))
            except Exception as exc:          # reported, never silent
                log.exception("Geography test failed")
                results.put(("error", key, digest, None,
                             f"{type(exc).__name__}: {exc}"))
            finally:
                np.random.set_state(rng)

        self._rules_thread = threading.Thread(target=work, daemon=True,
                                              name="rules-test")
        self._rules_thread.start()

    def _rules_probe_start(self, k: int):
        """(plan, name) the probe starts from: the plan on screen, else the
        loaded starting plan, when either has k districts; else (None, "")
        and the worker builds one."""
        n = len(self.runner.populations)
        with self.state._lock:
            cands = ((self.state.current_assignment, "current plan"),
                     (self.state.hot_start_assignment, "starting plan"))
            for plan, name in cands:
                if plan is not None and len(plan) == n \
                        and int(plan.max()) + 1 == k:
                    return np.asarray(plan).astype(np.int32, copy=True), name
        return None, ""

    def _cancel_rules_test(self) -> None:
        if self._rules_busy():
            self._rules_cancel.set()
        self._rules_request = None

    def _reset_rules_for_new_map(self) -> None:
        """A new file: what was measured was the old map's."""
        self._cancel_rules_test()
        self._rules_shown.clear()
        self._rules_test_now = None
        self._compliance_ev = None
        self._compliance_idle = None
        self._compliance_sig = None
        for key in (WASSERMAN, HOUSE):
            if self._rules_w[key]:
                self._rules_set_status(key, "Not run yet.", "muted")

    def _tick_rules(self) -> None:
        """Install what the worker sent. Called once per frame."""
        while True:
            try:
                kind, key, digest, payload, note = self._rules_results.get_nowait()
            except Empty:
                break
            # A fresh measurement suggests settings, except into the active
            # rule set's dialog, which shows what is in force -- unless the
            # person asked for it with Re-run.
            suggest = self._rules_forced or self._rules_active != key
            if kind == "progress":
                self._rules_set_status(key, payload, "muted")
            elif kind == "test":
                self._rules_tests.setdefault(digest, payload)
                self._install_rules_test(key, payload, "Probing moves...",
                                         suggest=suggest)
            elif kind == "done":
                self._rules_tests[digest] = payload
                self._save_rules_test(digest, payload)
                when = time.strftime("%H:%M")
                self._install_rules_test(
                    key, payload, f"Tested at {when}." + (f" {note}" if note else ""),
                    suggest=suggest)
            elif kind == "cancelled":
                self._rules_set_status(key, "Test stopped.", "muted")
            elif kind == "error":
                self._rules_set_status(key, f"Test failed: {note}", "warning")
        if self._rules_thread is not None and not self._rules_busy():
            self._rules_thread = None
            self._rules_running = None
            if self._rules_request is not None:
                key, force = self._rules_request
                self._rules_request = None
                self._start_rules_test(key, force)

    def _rules_set_status(self, key: str, text: str, token: str) -> None:
        item = self._rules_w[key].get("status")
        if item and dpg.does_item_exist(item):
            dpg.set_value(item, text)
            self.theme.retoken(item, token)

    # ── Disk cache ───────────────────────────────────────────────────────────

    def _rules_cache_path(self) -> Path:
        return cache_dir() / _GEO_FILE

    def _read_rules_cache(self) -> dict:
        try:
            data = json.loads(self._rules_cache_path().read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _load_rules_test(self, digest: str):
        text = self._read_rules_cache().get(digest)
        if not isinstance(text, str):
            return None
        try:
            return GEO.GeographyTest.from_json(text)
        except Exception:
            log.debug("Ignoring an unreadable geography test", exc_info=True)
            return None

    def _save_rules_test(self, digest: str, test) -> None:
        entries = self._read_rules_cache()
        entries.pop(digest, None)
        entries[digest] = test.to_json()
        for stale in list(entries)[:max(0, len(entries) - _GEO_MAX)]:
            entries.pop(stale, None)
        try:
            path = self._rules_cache_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(entries), encoding="utf-8")
        except Exception:
            log.debug("Could not write the geography test cache", exc_info=True)

    # ── Showing a test ───────────────────────────────────────────────────────

    def _install_rules_test(self, key: str, test, status: str, *,
                            suggest: bool) -> None:
        """Show ``test`` in its dialog; with ``suggest``, put the guided
        settings it implies on the dialog's widgets."""
        self._rules_shown[key] = test.key
        self._rules_set_status(key, status, "muted")
        self._show_rules_test(key, test)
        if key == WASSERMAN:
            self._rules_test_now = test
            if suggest:
                self._write_wasserman_guide(GU.suggest_wasserman(
                    test, tolerance=self._rules_test_tolerance(WASSERMAN)))
            else:
                self._write_wasserman_live()
        self._rules_refresh_notes(key)

    def _show_rules_test(self, key: str, test) -> None:
        w = self._rules_w[key]
        dpg.set_value(w["summary"], (
            f"Ideal population {test.ideal:,.0f}. At {_pct(test.tolerance)} "
            f"a district may be {test.people_tol:,} people off ideal: "
            f"{test.low:,} to {test.high:,}."))
        gran = (f"Units: median {test.unit_median:,.0f} people, 90th "
                f"percentile {test.unit_p90:,.0f}, against a band "
                f"{test.band_width:,} wide.")
        if test.granularity_warning:
            gran += (" The median unit is larger than the band: single-unit "
                     "flips cannot balance populations well.")
        dpg.set_value(w["granularity"], gran)
        self.theme.retoken(w["granularity"],
                           "warning" if test.granularity_warning else "muted")
        if test.n_counties:
            state = (f"Statewide: rule 3 requires {test.total_required} whole "
                     f"district(s) in {test.counties_required} county(ies); "
                     f"rule 4 allows {test.split_cap} splits (k - 1), and "
                     f"population alone forces at least "
                     f"{test.split_lower_bound}. {test.cross_share:.1%} of "
                     f"unit edges cross a county line.")
        else:
            state = ("No County column is loaded, so rules 3 and 4 have "
                     "nothing to count.")
        if key == WASSERMAN and test.n_subunits:
            big = test.big_pieces
            state += (f"\nRule 5: {test.n_subunits:,} sub-unit(s) in "
                      f"{test.n_pieces:,} piece(s) (a sub-unit's part of one "
                      f"county); {len(big)} larger than one district"
                      + (": " + ", ".join(f"{p.name} (min {p.min_d})"
                                          for p in big[:8])
                         + (f" and {len(big) - 8} more" if len(big) > 8 else "")
                         if big else "")
                      + f". {test.subunit_cross_share:.1%} of real unit edges "
                        f"cross a sub-unit line.")
        dpg.set_value(w["statewide"], state)
        dpg.set_value(w["feasibility"], test.feasibility)
        table = f"rules_{key}_table"
        dpg.delete_item(table, children_only=True, slot=1)
        for row in test.counties:
            flags = [f for f, on in (("exact fit", row.exact_fit),
                                     ("link", row.link),
                                     ("leftover short", row.short)) if on]
            if key == HOUSE and row.house_class:
                flags.insert(0, row.house_class)
            with dpg.table_row(parent=table):
                dpg.add_text(row.name)
                dpg.add_text(f"{row.pop:,.0f}")
                dpg.add_text(f"{row.ratio:.2f}")
                dpg.add_text(str(row.required))
                dpg.add_text(f"{row.leftover:,.0f}")
                dpg.add_text(", ".join(flags))
        dpg.set_value(w["probe"], PR.summary_text(test.probe))

    # ── Wasserman guided settings ────────────────────────────────────────────

    def _rules_word(self, strength: float) -> str:
        label = G.strength_label(strength, exact=True)
        return label if label in _LADDER_ITEMS else _CUSTOM

    def _set_word(self, combo, strength: float) -> None:
        word = self._rules_word(strength)
        items = list(_LADDER_ITEMS) + ([_CUSTOM] if word == _CUSTOM else [])
        if dpg.get_item_configuration(combo)["items"] != items:
            dpg.configure_item(combo, items=items)
        if dpg.get_value(combo) != word:
            dpg.set_value(combo, word)

    def _popdev_reference(self) -> float:
        return float(G.active_reference().get("pop_deviation", 60.0))

    def _write_wasserman_guide(self, g: GU.WassermanGuide) -> None:
        w = self._rules_w[WASSERMAN]
        self._rules_p95 = g.p95
        dpg.set_value(w["staged"], g.staged)
        dpg.set_value(w["staged_tol"], g.staged_tolerance * 100.0)
        dpg.set_value(w["staged_reach"], int(round(g.staged_reach * 100)))
        dpg.set_value(w["tp_weight"], int(g.weight_tp))
        dpg.set_value(w["dominance"], round(g.dominance, 2))
        dpg.set_value(w["wass_weight"], int(g.weight_wasserman))
        dpg.set_value(w["ramp"], g.ramp)
        dpg.set_value(w["ramp_start"], int(round(g.ramp_start_share * 100)))
        dpg.set_value(w["ramp_end"], int(round(g.ramp_end * 100)))
        dpg.set_value(w["popdev_weight"], float(g.weight_popdev))
        dpg.set_value(w["bias"], int(g.county_bias))
        if g.has_subunits:
            dpg.set_value(w["sub_weight"], float(g.weight_subunits))
            dpg.set_value(w["sub_bias"], int(g.subunit_bias))
            dpg.set_value(w["rule5_allowed"], int(g.rule5_allowed))
        dpg.set_value(w["iters"], int(g.iterations))
        dpg.set_value(w["temp"], float(g.initial_temp))
        dpg.set_value(w["compliant"], g.compliant_start)
        dpg.set_value(w["recal"], g.recalibrate)
        self._sync_rules_words()

    def _write_wasserman_live(self) -> None:
        """The active rule set's settings as they stand on the widgets now,
        so its dialog shows what is in force rather than fresh suggestions."""
        w = self._rules_w[WASSERMAN]
        s = self._rules_settings
        test = self._rules_test_now
        self._rules_p95 = GU.perimeter_scale(test)
        dpg.set_value(w["tol"], float(s["tolerance_pct"]))
        dpg.set_value(w["staged"], bool(s["staged_start"]))
        dpg.set_value(w["staged_tol"], float(s["staged_tolerance_pct"]))
        dpg.set_value(w["staged_reach"], int(s["staged_reach_pct"]))
        dpg.set_value(w["ramp"], bool(s["ramp"]))
        dpg.set_value(w["ramp_start"], int(s["ramp_start_pct"]))
        dpg.set_value(w["ramp_end"], int(s["ramp_end_pct"]))
        dpg.set_value(w["compliant"], bool(s["compliant_start"]))
        tp = int(dpg.get_value(self._w_total_perimeter))
        wass = int(dpg.get_value(self._w_wasserman_splits))
        dpg.set_value(w["tp_weight"], tp)
        dpg.set_value(w["wass_weight"], wass)
        mult = GU.multiple_of(wass, tp, self._rules_p95)
        dpg.set_value(w["dominance"], round(mult, 2) if np.isfinite(mult)
                      else float(s["dominance"]))
        dpg.set_value(w["popdev_weight"],
                      float(dpg.get_value(self._w_pop_deviation))
                      if dpg.get_value(self._popdev_enabled) else 0.0)
        dpg.set_value(w["bias"], int(dpg.get_value(self._county_bias)))
        dpg.set_value(w["iters"], int(dpg.get_value(self._iterations)))
        dpg.set_value(w["temp"], float(dpg.get_value(self._temp_fixed)))
        dpg.set_value(w["sub_weight"],
                      float(dpg.get_value(self._w_wasserman_subunits)))
        dpg.set_value(w["sub_bias"], int(s.get("subunit_bias", 1)))
        dpg.set_value(w["rule5_allowed"], int(s.get("rule5_allowed", 0)))
        self._sync_rules_words()

    def _sync_rules_words(self) -> None:
        w = self._rules_w[WASSERMAN]
        self._set_word(w["tp_word"], GU.tp_strength(dpg.get_value(w["tp_weight"])))
        self._set_word(w["wass_word"],
                       GU.dominance_strength(dpg.get_value(w["dominance"])))
        self._set_word(w["popdev_word"], GU.popdev_strength(
            dpg.get_value(w["popdev_weight"]), self._popdev_reference()))

    def _rules_follow(self, *, weight: bool = True, temp: bool = True) -> None:
        """Values that follow others: the Wasserman weight from the multiple
        and the Total Perimeter weight; the temperature from both."""
        w = self._rules_w[WASSERMAN]
        tp = float(dpg.get_value(w["tp_weight"]))
        if weight:
            dpg.set_value(w["wass_weight"], GU.wasserman_weight(
                float(dpg.get_value(w["dominance"])), tp, self._rules_p95))
            if self._rules_has_subunits():
                dpg.set_value(w["sub_weight"], GU.subunit_weight(
                    float(dpg.get_value(w["wass_weight"]))))
        if temp:
            start = (dpg.get_value(w["ramp_start"]) / 100.0
                     if dpg.get_value(w["ramp"]) else 1.0)
            w_sub = (float(dpg.get_value(w["sub_weight"]))
                     if self._rules_has_subunits() else 0.0)
            dpg.set_value(w["temp"], GU.initial_temperature(
                self._rules_test_now, tp, float(dpg.get_value(w["wass_weight"])),
                start, w_sub))

    def _on_rules_word(self, sender, value, field) -> None:
        if value == _CUSTOM:
            self._sync_rules_words()
            return
        strength = dict(G.LADDER)[value]
        w = self._rules_w[WASSERMAN]
        if field == "tp":
            dpg.set_value(w["tp_weight"], GU.tp_weight(strength))
            self._rules_follow()
        elif field == "wass":
            dpg.set_value(w["dominance"], round(GU.dominance(strength), 2))
            self._rules_follow()
        elif field == "popdev":
            dpg.set_value(w["popdev_weight"], GU.popdev_weight(
                strength, self._popdev_reference()))
        self._sync_rules_words()
        self._rules_refresh_notes(WASSERMAN)

    def _on_rules_number(self, sender, value, field) -> None:
        w = self._rules_w[WASSERMAN]
        if field in ("tp_weight", "dominance"):
            self._rules_follow()
        elif field == "wass_weight":
            mult = GU.multiple_of(float(value), float(dpg.get_value(w["tp_weight"])),
                                  self._rules_p95)
            if np.isfinite(mult):
                dpg.set_value(w["dominance"], round(mult, 2))
            if self._rules_has_subunits():
                dpg.set_value(w["sub_weight"], GU.subunit_weight(float(value)))
            self._rules_follow(weight=False)
        elif field == "sub_weight":
            self._rules_follow(weight=False)
        self._sync_rules_words()
        self._rules_refresh_notes(WASSERMAN)

    def _on_rules_edit(self, *_args) -> None:
        w = self._rules_w[WASSERMAN]
        if _args and _args[0] in (w.get("ramp"), w.get("ramp_start")):
            self._rules_follow(weight=False)
        self._rules_refresh_notes(WASSERMAN)
        self._rules_refresh_notes(HOUSE)

    def _rules_refresh_notes(self, key: str) -> None:
        """The lines under the settings, and what Apply will do."""
        w = self._rules_w[key]
        if not w:
            return
        stem = self._rules_preset_name(key)
        if key == HOUSE:
            dpg.set_value(w["apply_note"], (
                "Apply turns the county rule on for the next run with the "
                "settings above, makes this the active rule set, adds the Rule "
                "compliance card, and saves the settings to "
                f"presets/{stem}."))
            return
        test = self._rules_test_now
        tol = float(dpg.get_value(w["tol"]))
        staged = bool(dpg.get_value(w["staged"]))
        if test is not None and test.granularity_warning:
            dpg.set_value(w["staged_note"], (
                "Suggested: the median unit is larger than the band, so the "
                "run starts looser and tightens."))
        else:
            dpg.set_value(w["staged_note"], (
                "Not needed: the units are fine enough for the band."
                if test is not None else ""))
        tp = float(dpg.get_value(w["tp_weight"]))
        wass = float(dpg.get_value(w["wass_weight"]))
        mult = GU.multiple_of(wass, tp, self._rules_p95)
        if test is not None and test.probe is not None and test.probe.n:
            dpg.set_value(w["wass_note"], (
                f"The probe's 95th-percentile move changes the Total "
                f"Perimeter penalty by {self._rules_p95:.3g}; at these "
                f"weights one violation (10 points) costs "
                f"{wass * 10:,.0f} against {tp * self._rules_p95:,.1f}, "
                f"{mult:.1f}x."))
        else:
            dpg.set_value(w["wass_note"], (
                "No probe yet: the multiple is against a 1-point move."))
        if test is not None:
            dpg.set_value(w["bias_note"], (
                f"{test.cross_share:.1%} of real unit edges cross a county "
                f"line; suggested B = clamp(2 / share, 2, 10) = "
                f"{GU.county_bias(test.cross_share)}."))
            if test.n_subunits:
                dpg.set_value(w["sub_bias_note"], (
                    f"{test.subunit_cross_share:.1%} of real unit edges cross "
                    f"a sub-unit line; suggested clamp(2 / share, 2, 10), at "
                    f"most the County-Edge Bias = "
                    f"{GU.subunit_bias(test.subunit_cross_share, int(dpg.get_value(w['bias'])))}."))
            dpg.set_value(w["iters_note"], (
                f"Suggested 100 x sqrt({test.n_units:,} units x "
                f"{test.num_districts} districts) = "
                f"{GU.iterations(test.n_units, test.num_districts):,}."))
        if self._rules_has_subunits():
            sub_w = float(dpg.get_value(w["sub_weight"]))
            share = sub_w / wass if wass > 0 else 0.0
            dpg.set_value(w["sub_note"], (
                f"Suggested: a third of the county weight, "
                f"{GU.subunit_weight(wass):g}, so counties come first when "
                f"they conflict with cities. At {sub_w:g} one unit of excess "
                f"costs {sub_w * 10:,.1f}"
                + (f", {share:.2f}x a county violation." if wass > 0 else ".")))
        dpg.set_value(w["temp_note"], (
            "The probe's median change in the total score at the starting "
            "weights (the ramp's share of the Wasserman weight), so the run "
            "starts as willing to take a typical step uphill as down. Follows "
            "the weights."))
        start = (_pct(float(dpg.get_value(w["staged_tol"])) / 100.0)
                 if staged else _pct(tol / 100.0))
        recal = bool(dpg.get_value(w["recal"]))
        dpg.set_value(w["apply_note"], (
            "Apply turns on Wasserman rules"
            + (" (with rule 5)" if self._rules_has_subunits() else "")
            + f" and Total Perimeter at the "
            f"weights above and switches off the scores ticked under Turn "
            f"off; sets the population tolerance to {start}"
            + (", with the Tolerance Ratchet reaching "
               f"{_pct(tol / 100.0)} on schedule" if staged else "")
            + f", {int(dpg.get_value(w['iters'])):,} iterations, County-Edge "
              f"Bias and a fixed initial temperature"
            + ("; recalibrates Goals to this map" if recal else "")
            + "; makes this the active rule set, adds the Rule compliance "
              f"card, and saves everything to presets/{stem}."))

    # ── Apply and Clear ──────────────────────────────────────────────────────

    def _rules_preset_dir(self) -> Path:
        return Path(self._rules_preset_folder or presets_dir())

    def _rules_preset_name(self, key: str) -> str:
        stem = "map"
        path = self.state.shapefile_path
        if path:
            stem = Path(path).stem
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
        return f"{RULE_SETS[key].preset_stem}_{safe}.toml"

    def _on_rules_apply(self, _sender, _value, key) -> None:
        if self._queue_session_action(self._on_rules_apply, None, None, key):
            return
        if self.runner is None or self.runner.gdf is None:
            dpg.set_value(self._rules_w[key]["applied"],
                          "Open a map before applying a rule set.")
            return
        if self._live_run_active():
            dpg.set_value(self._rules_w[key]["applied"],
                          "Stop the run first: a rule set changes run "
                          "settings a running chain cannot take.")
            return
        if key == WASSERMAN:
            self._apply_wasserman()
        else:
            self._apply_house()
        path = self._write_rules_preset(key)
        note = (f"Applied. Saved to presets/{path.name}." if path is not None
                else "Applied. The preset file could not be written (see log).")
        dpg.set_value(self._rules_w[key]["applied"], note)
        self.state.update(status_message=f"Rule set applied: "
                                         f"{RULE_SETS[key].title}.")

    def _apply_wasserman(self) -> None:
        w = self._rules_w[WASSERMAN]
        if self._rules_active == HOUSE:
            self._deactivate_rule_set()
        tol = float(dpg.get_value(w["tol"]))
        staged = bool(dpg.get_value(w["staged"]))
        staged_tol = float(dpg.get_value(w["staged_tol"]))
        if staged and staged_tol <= tol:
            staged = False          # nothing to stage from
        p = self._preset_from_widgets()
        p["total_perimeter"].update(enabled=True,
                                    weight=int(dpg.get_value(w["tp_weight"])))
        wass = int(dpg.get_value(w["wass_weight"]))
        p["wasserman_rules"].update(enabled=wass > 0, weight_splits=wass,
                                    weight_shortfall=wass)
        if self._rules_has_subunits():
            p["wasserman_rules"]["weight_subunits"] = float(
                dpg.get_value(w["sub_weight"]))
        popdev = float(dpg.get_value(w["popdev_weight"]))
        p["pop_deviation"].update(enabled=popdev > 0,
                                  weight=popdev if popdev > 0
                                  else p["pop_deviation"]["weight"])
        for sec, _label, _on in _GEO_OFF:
            if dpg.get_value(w[f"off_{sec}"]):
                p[sec]["enabled"] = False
        p["county_bias"].update(enabled=True,
                                multiplier=int(dpg.get_value(w["bias"])))
        # Weights the rule set chose stay the rule set's: re-anchoring
        # would move them during the run.
        p["reanchor"]["mode"] = "off"
        has_sub = self._rules_has_subunits()
        self._rules_settings = {
            **self._rules_settings,
            "active": WASSERMAN, "tolerance_pct": tol, "staged_start": staged,
            "staged_tolerance_pct": staged_tol,
            "staged_reach_pct": int(dpg.get_value(w["staged_reach"])),
            "ramp": bool(dpg.get_value(w["ramp"])),
            "ramp_start_pct": int(dpg.get_value(w["ramp_start"])),
            "ramp_end_pct": int(dpg.get_value(w["ramp_end"])),
            "dominance": float(dpg.get_value(w["dominance"])),
            "compliant_start": bool(dpg.get_value(w["compliant"])),
            "iterations": int(dpg.get_value(w["iters"])),
            "initial_temp": float(dpg.get_value(w["temp"])),
            "subunit_bias": (int(dpg.get_value(w["sub_bias"])) if has_sub
                             else int(self._rules_settings.get("subunit_bias", 1))),
            "rule5_allowed": int(dpg.get_value(w["rule5_allowed"])),
        }
        p["rule_set"] = dict(self._rules_settings)
        # Through the Goals panel's path, which keeps Hinge as it is: a rule
        # set is not a preset file, and Hinge belongs to neither.
        self._apply_goal_preset(p)
        self._apply_rules_run_settings(p["rule_set"])
        if dpg.get_value(w["recal"]) and not self._calibration_blocked():
            self._on_calibrate()

    def _apply_house(self) -> None:
        if self._rules_active == WASSERMAN:
            self._deactivate_rule_set()
        self._rules_settings = {
            **self._rules_settings, "active": HOUSE,
            "compliant_start": bool(dpg.get_value(
                self._rules_w[HOUSE]["compliant"]))}
        if not dpg.get_value(self._rule_enabled):
            dpg.set_value(self._rule_enabled, True)
            self._on_county_rule_toggle()
        self._activate_rule_set(HOUSE)

    def _apply_rules_run_settings(self, section: dict) -> None:
        """A Wasserman rule set's run settings: tolerance, iterations and the
        fixed starting temperature. From Apply, and from a preset file --
        never from a Goals edit, which would put back a value set by hand."""
        if section.get("active") != WASSERMAN:
            return
        tol = float(section["tolerance_pct"])
        if section.get("staged_start"):
            tol = max(tol, float(section["staged_tolerance_pct"]))
        self._preset_set(self._tolerance, min(10.0, max(0.1, tol)))
        self._sync_tolerance_people()
        # The limit is the rule's own; a ratchet of the run's own would move
        # it (a staged start has the ratchet's schedule built in).
        dpg.set_value(self._tolerance_ratchet_mode, "Off")
        if int(section.get("iterations", 0)) > 0:
            dpg.set_value(self._iterations, int(section["iterations"]))
        if float(section.get("initial_temp", 0.0)) > 0:
            dpg.set_value(self._ann_enabled, True)
            self._on_ann_toggle()
            dpg.set_value(self._temp_mode, self._TEMP_MODES[1])
            dpg.set_value(self._temp_fixed, float(section["initial_temp"]))
            dpg.set_value(self._cool_mode, "Guided (recommended)")
            self._on_temp_mode()
            self._on_cool_mode()

    def _activate_rule_set(self, key: str) -> None:
        self._rules_active = key
        self._rules_settings["active"] = key
        self._compliance_ev = None
        self._compliance_idle = None
        self._compliance_sig = None
        self._sync_rules_menu()
        self._visual_needs_sig = None
        self._set_visual("compliance", True)

    def _deactivate_rule_set(self) -> None:
        """No rule set: the rule's own switch goes off and the card hides."""
        key = self._rules_active
        self._rules_active = NONE
        self._rules_settings["active"] = NONE
        if key == HOUSE and dpg.get_value(self._rule_enabled):
            dpg.set_value(self._rule_enabled, False)
            self._on_county_rule_toggle()
        elif key == WASSERMAN and dpg.get_value(self._wass_enabled):
            dpg.set_value(self._wass_enabled, False)
            self._on_wass_toggle()
        self._compliance_ev = None
        self._compliance_idle = None
        self._compliance_sig = None
        self._sync_rules_menu()
        self._visual_needs_sig = None
        if self._visuals.is_shown("compliance"):
            self._set_visual("compliance", False)

    def _on_clear_rule_set(self, *_args) -> None:
        if self._rules_active == NONE:
            return
        name = RULE_SETS[self._rules_active].title
        self._deactivate_rule_set()
        self.state.update(status_message=f"Rule set cleared: {name}.")

    def _sync_house_rule_set(self, on: bool) -> None:
        """The House rule's switch moved (Apply, Clear, a preset): its rule
        set follows."""
        if on and self._rules_active != HOUSE:
            if self._rules_active == WASSERMAN:
                self._deactivate_rule_set()
            self._activate_rule_set(HOUSE)
        elif not on and self._rules_active == HOUSE:
            self._deactivate_rule_set()

    def _write_rules_preset(self, key: str) -> Path | None:
        from mosaic.presets import write_preset
        path = self._rules_preset_dir() / self._rules_preset_name(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_preset(path, self._preset_from_widgets(geography=True))
        except Exception:
            log.exception("Could not write the rule set preset")
            return None
        self._rules_last_preset = str(path)
        self._push_recent_preset(str(path))
        return path

    # ── The run and presets ──────────────────────────────────────────────────

    def _rule_set_run(self) -> RuleSetRun | None:
        """What the next run needs from the active rule set, or None."""
        key = self._rules_active
        if key == NONE:
            return None
        s = self._rules_settings
        has_county = self.runner is not None and self.runner.county_array is not None
        if key == HOUSE:
            return RuleSetRun(HOUSE, tolerance=self._rules_legal(),
                              compliant_start=bool(s["compliant_start"])
                              and has_county)
        return RuleSetRun(
            WASSERMAN, tolerance=float(s["tolerance_pct"]) / 100.0,
            staged=bool(s["staged_start"]),
            staged_reach=float(s["staged_reach_pct"]) / 100.0,
            ramp=bool(s["ramp"]),
            ramp_start_share=float(s["ramp_start_pct"]) / 100.0,
            ramp_end=float(s["ramp_end_pct"]) / 100.0,
            compliant_start=bool(s["compliant_start"]) and has_county,
            subunit_bias=float(max(1, int(s.get("subunit_bias", 1)))),
            rule5_allowed=max(0, int(s.get("rule5_allowed", 0))))

    def _rules_preset_values(self, geography: bool = False) -> dict:
        """The rule_set preset section: the active rule set and its
        settings, and with ``geography`` its geography test (as JSON) when
        one is on screen for it. Only preset files carry the test; the
        configuration history keeps a snapshot per run and leaves it out."""
        out = dict(self._rules_settings)
        out["active"] = self._rules_active
        geo = ""
        if geography and self._rules_active != NONE:
            digest = self._rules_shown.get(self._rules_active)
            test = self._rules_tests.get(digest) if digest else None
            if test is not None:
                geo = test.to_json()
        out["geography"] = geo
        return out

    def _apply_rules_preset(self, section: dict) -> None:
        """A preset's rule_set section, after its scores: which rule set is
        active, and with what. A preset written before rule sets read
        "none", unless its House rule was on."""
        settings = {k: v for k, v in section.items() if k != "geography"}
        settings["geography"] = ""
        geo = section.get("geography") or ""
        if geo:
            try:
                test = GEO.GeographyTest.from_json(geo)
                if test.key:
                    self._rules_tests.setdefault(test.key, test)
            except Exception:
                log.debug("Ignoring a preset's geography test", exc_info=True)
        want = section.get("active", NONE)
        house_on = bool(dpg.get_value(self._rule_enabled))
        if want == WASSERMAN:
            if house_on:
                dpg.set_value(self._rule_enabled, False)
                self._on_county_rule_toggle()
            self._rules_settings = {**self._rules_settings, **settings}
            if self._rules_active != WASSERMAN:
                self._activate_rule_set(WASSERMAN)
            self._rules_settings["active"] = WASSERMAN
            return
        if want == HOUSE or house_on:
            self._rules_settings = {**self._rules_settings, **settings,
                                    "active": HOUSE}
            if not house_on:
                dpg.set_value(self._rule_enabled, True)
                self._on_county_rule_toggle()
            if self._rules_active != HOUSE:
                self._activate_rule_set(HOUSE)
            return
        self._rules_settings = {**self._rules_settings, **settings,
                                "active": NONE}
        if self._rules_active == WASSERMAN:
            # The preset's own Wasserman switch has been applied already;
            # only the rule set itself goes.
            self._rules_active = NONE
            self._compliance_ev = None
            self._sync_rules_menu()
            self._visual_needs_sig = None
            if self._visuals.is_shown("compliance"):
                self._set_visual("compliance", False)

    # ── The Rule compliance card ─────────────────────────────────────────────

    def _build_compliance_panel(self) -> None:
        with dpg.window(tag="panel_compliance", show=False, width=320,
                        height=240):
            with dpg.child_window(height=-1, border=False):
                self._compliance_title = self.theme.text("", "subheading")
                # Two columns, the measurement under the rule's name, so a
                # card as narrow as a docked slot still reads line by line.
                with dpg.table(header_row=False, borders_innerH=True,
                               policy=dpg.mvTable_SizingFixedFit,
                               tag="compliance_table"):
                    dpg.add_table_column(width_fixed=True,
                                         init_width_or_weight=40)
                    dpg.add_table_column(width_stretch=True)
                self._compliance_perimeter = dpg.add_text("")
                self._compliance_carved = self.theme.text("", "muted", wrap=0)
                dpg.add_spacer(height=2)
                self._compliance_best = self.theme.text("", "muted", wrap=0)
                with dpg.group(horizontal=True):
                    self._compliance_revert_btn = dpg.add_button(
                        label="Revert to best compliant", enabled=False,
                        callback=self._on_revert_best_compliant)
                    self._compliance_save_btn = dpg.add_button(
                        label="Save", enabled=False,
                        callback=self._on_save_best_compliant)
                    self._tooltip(self._compliance_save_btn,
                                  "Save the best compliant plan's "
                                  "assignments (also File > Save Best "
                                  "Compliant Plan).")

    def _compliance_evaluator(self, k: int):
        rs = self._rule_set_run()
        r = self.runner
        if rs is None or r is None or k < 1:
            return None
        sig = (rs.key, rs.tolerance, rs.rule5_allowed, k, id(r.populations),
               id(r.county_array), id(getattr(r, "subunit_array", None)))
        if self._compliance_ev is None or self._compliance_ev[0] != sig:
            self._compliance_ev = (sig, r.compliance_evaluator(rs, k))
        return self._compliance_ev[1]

    def _update_compliance(self) -> None:
        """The card: the run's own report while one is in flight; a fresh
        check of the plan on screen otherwise. Also gates the File menu's
        Save Best Compliant Plan."""
        with self.state._lock:
            status = self.state.status
            report = self.state.compliance
            assignment = self.state.current_assignment
            iteration = self.state.current_iteration
            k = self.state.num_districts
            best = self.state.best_compliant_assignment
            best_it = self.state.best_compliant_iteration
            best_val = self.state.best_compliant_value
            best_rep = self.state.best_compliant_report
            carved = self.state.carved_districts
            skipped = self.state.carve_skipped
        running = status in (AlgorithmStatus.RUNNING, AlgorithmStatus.PAUSED,
                             AlgorithmStatus.PARTITIONING)
        item = getattr(self, "_file_save_compliant_item", 0)
        if item:
            dpg.configure_item(item, enabled=best is not None and not running)
        if self._rules_active == NONE or not self._panel_live("panel_compliance"):
            return
        if not running and assignment is not None and self.runner is not None \
                and self.runner.populations is not None \
                and len(assignment) == len(self.runner.populations):
            sig = (id(assignment), iteration, self._rules_active,
                   self._compliance_ev[0] if self._compliance_ev else None)
            now = time.monotonic()
            if sig != self._compliance_sig and now - self._compliance_at >= _COMPLIANCE_EVERY:
                self._compliance_at = now
                n = max(int(k or 0), int(assignment.max()) + 1)
                ev = self._compliance_evaluator(n)
                self._compliance_idle = (ev.evaluate(assignment, iteration)
                                         if ev is not None else None)
                self._compliance_sig = (id(assignment), iteration,
                                        self._rules_active,
                                        self._compliance_ev[0]
                                        if self._compliance_ev else None)
            report = self._compliance_idle
        card = (id(report), id(best), best_it, best_val, running,
                tuple(carved), tuple(skipped), self._rules_active)
        if card == self._compliance_card_sig:
            return
        self._compliance_card_sig = card
        self._render_compliance(report, best, best_it, best_val, best_rep,
                                carved, skipped, running)

    def _render_compliance(self, report, best, best_it, best_val, best_rep,
                           carved, skipped, running) -> None:
        title = RULE_SETS[self._rules_active].title
        if report is None:
            dpg.set_value(self._compliance_title,
                          f"{title}: no plan to check yet.")
        else:
            verdict = ("every rule passes" if report.all_pass else
                       f"{len(report.failing)} rule(s) failing")
            dpg.set_value(self._compliance_title, f"{title}: {verdict}")
        dpg.delete_item("compliance_table", children_only=True, slot=1)
        for check in (report.checks if report is not None else ()):
            with dpg.table_row(parent="compliance_table"):
                # In a group, so its tooltip does not take a column of the row.
                with dpg.group():
                    mark = self.theme.text("PASS" if check.passed else "FAIL",
                                           "accent_green" if check.passed
                                           else "warning")
                    self._tooltip(mark, check.detail or check.value)
                with dpg.group():
                    dpg.add_text(check.label)
                    text = check.value + (f": {check.detail}" if check.detail
                                          else "")
                    self.theme.text(text, "muted", wrap=0)
        unit = ("km" if self.runner is not None
                and self.runner.perimeter_data is not None
                and self.runner.perimeter_data.units_to_km else "map units")
        if report is not None and report.perimeter_km is not None:
            dpg.set_value(self._compliance_perimeter,
                          f"Total perimeter {report.perimeter_km:,.1f} {unit}")
        else:
            dpg.set_value(self._compliance_perimeter, "")
        names = (self.runner.county_names if self.runner is not None
                 and self.runner.county_names else [])

        def cname(c: int) -> str:
            return names[c] if c < len(names) else str(c)

        if carved:
            text = (f"Compliant start carved {len(carved)} whole district(s): "
                    + ", ".join(f"{d + 1} in {cname(c)}" for d, c in carved))
            if skipped:
                text += "; could not carve " + ", ".join(cname(c) for c in skipped)
        else:
            text = ""
        dpg.set_value(self._compliance_carved, text)
        if best is None:
            dpg.set_value(self._compliance_best,
                          "Best compliant plan: none yet. It is kept apart "
                          "from the best-scoring plan once a run finds a plan "
                          "that passes every rule.")
        else:
            if self._rules_active == WASSERMAN and best_rep is not None \
                    and best_rep.perimeter_km is not None:
                what = f"total perimeter {best_rep.perimeter_km:,.1f} {unit}"
            else:
                what = f"score {best_val:,.1f}" if best_val is not None else ""
            dpg.set_value(self._compliance_best,
                          f"Best compliant plan: iteration {best_it:,}, {what}.")
        can = best is not None and not running
        dpg.configure_item(self._compliance_revert_btn, enabled=can)
        dpg.configure_item(self._compliance_save_btn, enabled=can)

    def _on_revert_best_compliant(self, *_args) -> None:
        """Show the best compliant plan, the way Revert to best shows the
        best-scoring one."""
        if self._queue_session_action(self._on_revert_best_compliant):
            return
        if self._ensemble_active:
            return
        if self.state.best_compliant_assignment is None:
            return
        if self._wait_for_workers(self._on_revert_best_compliant):
            return
        with self.state._lock:
            plan = self.state.best_compliant_assignment
            if plan is None:
                return
            plan = plan.copy()
            it = self.state.best_compliant_iteration
            score = self.state.best_compliant_score
            breakdown = dict(self.state.best_compliant_breakdown)
            cuts = self.state.best_compliant_cut_edges
            n_dist = self.state.num_districts
            max_iter = self.state.max_iterations
            init = (self.state.initial_assignment.copy()
                    if self.state.initial_assignment is not None else None)
            report = self.state.best_compliant_report
            self.state.history.truncate_after(it)
        self.state.request_stop()
        self.state.update(
            status=AlgorithmStatus.IDLE,
            status_message=f"Reverted to best compliant (iteration {it:,})",
            current_assignment=plan, current_score=score,
            current_cut_edges=cuts, current_iteration=it,
            score_breakdown=breakdown, compliance=report)
        if max_iter > 0:
            self._update_run_tiles(it / max_iter)
        if self.map_view is not None and self.map_view._loaded:
            self.map_view.render_assignment(plan, n_dist, init)

    def _on_save_best_compliant(self, *_args) -> None:
        with self.state._lock:
            plan = self.state.best_compliant_assignment
            plan = plan.copy() if plan is not None else None
        if plan is None or self.runner is None:
            return
        from datetime import datetime
        name = f"assignments_compliant_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        import os
        if os.name == "nt":
            path = self._native_save_csv(name)
            if not path:
                return
            out = Path(path)
            if out.suffix.lower() != ".csv":
                out = out.with_suffix(".csv")
        else:
            out = output_dir() / f"{name}.csv"
        self._do_export_to_path(out, assignment=plan)
