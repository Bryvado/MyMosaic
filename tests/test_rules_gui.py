"""The Rules menu in the real window: the menu, the two rule-set dialogs,
the geography test and its cache, Apply and Clear, the compliance card,
and the best compliant plan's Revert and Save. Drives the shared `app`
fixture on the North Carolina sample at k = 14."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np
import pytest

from mosaic.gui.state import AlgorithmStatus
from mosaic.presets import read_preset
from mosaic.rules import HOUSE, WASSERMAN, RuleSetRun
from mosaic.rules import probe as PR
from mosaic.rules.compliance import ComplianceReport
from mosaic.rules.geography import GeographyTest

ROOT = Path(__file__).resolve().parents[1]
SHAPEFILE = ROOT / "shapefiles" / "North_Carolina_Simplified.shp"
K = 14

# Run settings Apply changes; put back after every test.
_RUN_ATTRS = ("_num_districts", "_tolerance", "_tolerance_ratchet_mode",
              "_iterations", "_ann_enabled", "_temp_mode", "_temp_fixed",
              "_cool_mode", "_seed")


def _pump(app, until, timeout: float = 180.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.run_frame()
        if until():
            return True
    return False


@pytest.fixture(scope="module")
def loaded(app):
    if app.runner is None or app.runner.graph is None:
        app._on_shapefile_selected(None, {"file_path_name": str(SHAPEFILE)})
        assert _pump(app, lambda: dpg.is_item_shown("shp_dialog")
                     or app.state.get("status")[0] == AlgorithmStatus.ERROR)
        app._shp_dialog._on_confirm_click()
    assert _pump(app, lambda: (app.runner.graph is not None
                               and app.map_view is not None
                               and app.map_view._loaded)
                 or app.state.get("status")[0] == AlgorithmStatus.ERROR), (
        app.state.error_message or "the map never loaded")
    return app


@pytest.fixture
def rules(loaded, tmp_path, monkeypatch):
    """The window at k = 14, with the geography cache, calibration, exports
    and rule-set presets written under tmp_path; everything put back after."""
    app = loaded
    monkeypatch.setenv("MOSAIC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(app, "_save_recent_presets", lambda: None)
    recent = list(app._recent_presets)
    app._rules_preset_folder = str(tmp_path / "presets")
    saved_run = {a: dpg.get_value(getattr(app, a)) for a in _RUN_ATTRS}
    saved_preset = app._preset_from_widgets()
    app._rules_tests.clear()
    app._rules_shown.clear()
    dpg.set_value(app._num_districts, K)
    yield app
    app._cancel_rules_test()
    app._cancel_calibration()
    app.state.request_stop()
    assert _pump(app, lambda: not app._rules_busy()
                 and not app._calibration_busy()
                 and app.state.status not in (AlgorithmStatus.RUNNING,
                                              AlgorithmStatus.PAUSED,
                                              AlgorithmStatus.PARTITIONING),
                 120)
    for _ in range(3):
        app.run_frame()
    app._on_clear_rule_set()
    app._apply_preset(saved_preset)
    for attr, value in saved_run.items():
        dpg.set_value(getattr(app, attr), value)
    app._on_ann_toggle()
    app._on_temp_mode()
    app._on_cool_mode()
    app._sync_tolerance_people()
    app._reset_calibration()
    app._rules_preset_folder = None
    app._rules_tests.clear()
    app._rules_shown.clear()
    app._recent_presets = recent
    app._refresh_recent_presets_menu()
    for key in (WASSERMAN, HOUSE):
        dpg.configure_item(f"popup_rules_{key}", show=False)
    app.state.update(compliance=None, carved_districts=(), carve_skipped=(),
                     best_compliant_assignment=None, best_compliant_report=None,
                     best_compliant_value=None, best_compliant_iteration=0)
    assert app._rules_active == "none"


def _labels(parent) -> list[str]:
    return [dpg.get_item_label(c) or "" for c in dpg.get_item_children(parent, 1)]


def _texts(root) -> list[str]:
    """Every text item's value under ``root``, in order."""
    out = []
    for slot in dpg.get_item_children(root).values():
        for child in slot:
            if dpg.get_item_type(child) == "mvAppItemType::mvText":
                out.append(str(dpg.get_value(child)))
            out.extend(_texts(child))
    return out


def _tested(app, key=WASSERMAN, timeout=180.0) -> GeographyTest:
    """Wait for the dialog's test (and probe) to finish; return it."""
    w = app._rules_w[key]
    assert _pump(app, lambda: not app._rules_busy()
                 and dpg.get_value(w["status"]).startswith(("Tested", "Cached")),
                 timeout), dpg.get_value(w["status"])
    return app._rules_tests[app._rules_shown[key]]


def _apply(app, key=WASSERMAN, recalibrate=False) -> None:
    app._open_rules_dialog(key)
    _tested(app, key)
    if key == WASSERMAN:
        dpg.set_value(app._rules_w[key]["recal"], recalibrate)
    app._on_rules_apply(None, None, key)
    for _ in range(3):
        app.run_frame()


# ── The menu and the dialogs ────────────────────────────────────────────────

def test_the_rules_menu_sits_between_configuration_and_appearance(app):
    bar = _labels(dpg.get_item_parent("menu_rules"))
    i = bar.index("Rules")
    assert bar[i - 1] == "Configuration" and bar[i + 1] == "Appearance"
    assert {"Views", "Help", "Advanced"} <= set(bar)
    items = [x for x in _labels("menu_rules") if x]
    assert items == ["Least perimeter (Wasserman)...",
                     "Texas House county rule...",
                     "Active rule set: none", "Clear rule set"]
    assert not dpg.get_item_configuration(app._rules_clear_item)["enabled"]
    assert not dpg.get_item_configuration(app._rules_active_item)["enabled"]


@pytest.mark.parametrize("key", [WASSERMAN, HOUSE])
def test_each_dialog_has_the_three_sections(app, key):
    texts = _texts(f"popup_rules_{key}")
    sections = [texts.index(s) for s in ("1. Geography test",
                                         "2. Guided settings", "3. Apply")]
    assert sections == sorted(sections)


def test_classic_splitting_is_a_plain_score_again(app):
    assert not hasattr(app, "_cs_wasserman")
    labels = {dpg.get_item_label(i) or "" for i in dpg.get_all_items()}
    assert not any("Wasserman county rule" in x for x in labels)
    # The Wasserman terms are a score of their own.
    assert dpg.get_value(app._wass_enabled) is False


# ── The geography test ──────────────────────────────────────────────────────

def test_the_geography_test_runs_on_open_and_is_cached(rules, tmp_path):
    app = rules
    w = app._rules_w[WASSERMAN]
    app._open_rules_dialog(WASSERMAN)
    assert dpg.is_item_shown("popup_rules_wasserman")
    test = _tested(app)
    assert dpg.get_value(w["status"]).startswith("Tested at")

    # The numbers on screen are the test's.
    assert (test.num_districts, test.tolerance) == (K, 0.001)
    assert (test.total_required, test.split_cap) == (2, 13)
    assert "745 people off ideal" in dpg.get_value(w["summary"])
    assert "744,926 to 746,415" in dpg.get_value(w["summary"])
    assert "larger than the band" in dpg.get_value(w["granularity"])
    assert dpg.get_value(w["feasibility"]) == test.feasibility
    assert "allows 13 splits" in dpg.get_value(w["statewide"])
    rows = dpg.get_item_children("rules_wasserman_table", 1)
    assert len(rows) == len(test.counties) == 100
    first = [dpg.get_value(c) for c in dpg.get_item_children(rows[0], 1)]
    assert first[0] == test.counties[0].name
    # The probe sampled 500 proposals and accepted none.
    assert test.probe is not None and test.probe.n == 500
    assert dpg.get_value(w["probe"]) == PR.summary_text(test.probe)
    assert app.state.status is not AlgorithmStatus.RUNNING

    # Cached on disk, under this map, k and tolerance.
    cache = tmp_path / "data" / "cache" / "rules_geography.json"
    entries = json.loads(cache.read_text(encoding="utf-8"))
    assert GeographyTest.from_json(entries[test.key]) == test

    # Opened again: the cached result, no new measurement.
    app._close_rules_dialog(WASSERMAN)
    app._open_rules_dialog(WASSERMAN)
    assert dpg.get_value(w["status"]) == "Cached result."
    assert not app._rules_busy()
    # From disk, too, once the memory is cleared.
    app._rules_tests.clear()
    app._open_rules_dialog(WASSERMAN)
    assert dpg.get_value(w["status"]) == "Cached result."
    assert app._rules_tests[app._rules_shown[WASSERMAN]] == test

    # A different district count is a different test.
    dpg.set_value(app._num_districts, 13)
    app._open_rules_dialog(WASSERMAN)
    other = _tested(app)
    assert other.key != test.key and other.num_districts == 13
    dpg.set_value(app._num_districts, K)

    # Re-run measures again whatever the cache holds.
    app._open_rules_dialog(WASSERMAN)
    app._on_rules_rerun(None, None, WASSERMAN)
    assert app._rules_busy() or dpg.get_value(w["status"]) != "Cached result."
    again = _tested(app)
    assert dpg.get_value(w["status"]).startswith("Tested at")
    assert again.key == test.key


# ── Apply and Clear ─────────────────────────────────────────────────────────

def test_apply_puts_the_guided_settings_on_the_widgets(rules, tmp_path):
    app = rules
    w = app._rules_w[WASSERMAN]
    app._open_rules_dialog(WASSERMAN)
    test = _tested(app)
    want = {k: dpg.get_value(w[k]) for k in (
        "tp_weight", "wass_weight", "popdev_weight", "bias", "iters", "temp",
        "staged", "staged_tol", "dominance")}
    assert want["staged"] is True                  # the granularity warning
    assert want["staged_tol"] == pytest.approx(0.5)
    assert want["bias"] == 10                      # 2 / 17% clamps to 10
    assert want["iters"] == 19_000
    # One violation outweighs the probe's p95 perimeter move by 5x.
    p95 = test.probe.perimeter_p95
    assert want["wass_weight"] * 10 >= 5 * want["tp_weight"] * p95
    assert (want["wass_weight"] - 1) * 10 < 5 * want["tp_weight"] * p95
    assert dpg.get_value(w["wass_word"]) == "Dominant"
    assert dpg.get_value(w["tp_word"]) == "Very strong"
    assert dpg.get_value(w["compliant"]) is True
    assert dpg.get_value(w["recal"]) is True
    for sec in ("cut_edges", "holistic_compactness", "polsby_popper"):
        assert dpg.get_value(w[f"off_{sec}"]) is True

    dpg.set_value(app._cut_enabled, True)
    app._on_rules_apply(None, None, WASSERMAN)
    for _ in range(3):
        app.run_frame()

    # The rule set is active, in the menu and on the card.
    assert app._rules_active == WASSERMAN
    assert (dpg.get_item_label(app._rules_active_item)
            == "Active rule set: Least perimeter (Wasserman)")
    assert dpg.get_item_configuration(app._rules_clear_item)["enabled"]
    assert app._visuals.is_shown("compliance")

    # Scores: Total Perimeter the objective, the Wasserman rules dominant,
    # the shape scores off, County-Edge Bias at the suggestion.
    assert dpg.get_value(app._tp_enabled) is True
    assert dpg.get_value(app._w_total_perimeter) == want["tp_weight"]
    assert dpg.get_value(app._wass_enabled) is True
    assert dpg.get_value(app._w_wasserman_splits) == want["wass_weight"]
    assert dpg.get_value(app._w_wasserman_shortfall) == want["wass_weight"]
    assert dpg.get_value(app._cut_enabled) is False
    assert dpg.get_value(app._hc_enabled) is False
    assert dpg.get_value(app._pp_enabled) is False
    assert dpg.get_value(app._popdev_enabled) is True
    assert dpg.get_value(app._w_pop_deviation) == pytest.approx(
        want["popdev_weight"])
    assert dpg.get_value(app._county_bias_enabled) is True
    assert dpg.get_value(app._county_bias) == want["bias"]

    # Run settings: the staged start's looser tolerance, the iterations and
    # the fixed starting temperature.
    assert dpg.get_value(app._tolerance) == pytest.approx(0.5)
    assert dpg.get_value(app._tolerance_ratchet_mode) == "Off"
    assert dpg.get_value(app._iterations) == want["iters"]
    assert dpg.get_value(app._ann_enabled) is True
    assert dpg.get_value(app._temp_mode) == "Fixed"
    assert dpg.get_value(app._temp_fixed) == pytest.approx(want["temp"])
    assert app._rule_set_run() == RuleSetRun(
        WASSERMAN, 0.001, staged=True, staged_reach=0.7, ramp=True,
        ramp_start_share=0.2, ramp_end=0.4, compliant_start=True)
    assert app._capture_run_settings()
    assert app.state.rule_set == app._rule_set_run()
    assert app.state.annealing_config.temp_mode == "NOMINAL"
    assert app.state.annealing_config.initial_temp_factor == pytest.approx(
        want["temp"])

    # Goals recalibrate to this map.
    assert _pump(app, lambda: not app._calibration_busy(), 180)
    for _ in range(3):
        app.run_frame()
    assert "(default)" not in dpg.get_value(app._calib_note)

    # Everything went into presets/rules_wasserman_<map>.toml.
    path = tmp_path / "presets" / "rules_wasserman_North_Carolina_Simplified.toml"
    assert path.exists()
    assert "Saved to presets/rules_wasserman_North_Carolina_Simplified.toml" \
        in dpg.get_value(w["applied"])
    preset, notes = read_preset(path)
    assert not notes
    rs = preset["rule_set"]
    assert rs["active"] == WASSERMAN
    assert (rs["tolerance_pct"], rs["staged_start"], rs["staged_reach_pct"]) == (
        pytest.approx(0.1), True, 70)
    assert (rs["ramp"], rs["ramp_start_pct"], rs["ramp_end_pct"]) == (True, 20, 40)
    assert rs["iterations"] == want["iters"]
    assert rs["initial_temp"] == pytest.approx(want["temp"])
    assert GeographyTest.from_json(rs["geography"]) == test
    assert preset["total_perimeter"] == {"enabled": True,
                                         "weight": want["tp_weight"]}
    assert preset["wasserman_rules"]["weight_splits"] == want["wass_weight"]
    assert preset["county_bias"] == {"enabled": True,
                                     "multiplier": want["bias"]}

    # The dialog, opened again, shows what is in force, not a new suggestion.
    dpg.set_value(app._w_total_perimeter, want["tp_weight"] + 3)
    app._open_rules_dialog(WASSERMAN)
    assert dpg.get_value(w["tp_weight"]) == want["tp_weight"] + 3


def test_the_rules_preset_puts_the_rule_set_back(rules, tmp_path):
    app = rules
    _apply(app)
    path = tmp_path / "presets" / "rules_wasserman_North_Carolina_Simplified.toml"
    iters = dpg.get_value(app._iterations)
    app._on_clear_rule_set()
    dpg.set_value(app._iterations, 500)
    dpg.set_value(app._tolerance, 5.0)
    app._rules_tests.clear()
    app._apply_preset_from(str(path))
    for _ in range(3):
        app.run_frame()
    assert app._rules_active == WASSERMAN
    assert dpg.get_value(app._wass_enabled) is True
    assert dpg.get_value(app._iterations) == iters
    assert dpg.get_value(app._tolerance) == pytest.approx(0.5)
    assert dpg.get_value(app._temp_mode) == "Fixed"
    # The preset carried the geography test into the cache.
    assert len(app._rules_tests) == 1


def test_clear_turns_only_the_rule_set_off(rules):
    app = rules
    _apply(app)
    assert app._rules_active == WASSERMAN
    app._on_clear_rule_set()
    for _ in range(2):
        app.run_frame()
    assert app._rules_active == "none"
    assert dpg.get_item_label(app._rules_active_item) == "Active rule set: none"
    assert not dpg.get_item_configuration(app._rules_clear_item)["enabled"]
    assert dpg.get_value(app._wass_enabled) is False
    assert not app._visuals.is_shown("compliance")
    assert app._rule_set_run() is None
    # Every other setting stays as Apply left it.
    assert dpg.get_value(app._tp_enabled) is True
    assert dpg.get_value(app._temp_mode) == "Fixed"


def test_the_house_rule_set_and_switching_between_them(rules, tmp_path):
    app = rules
    app._open_rules_dialog(HOUSE)
    test = _tested(app, HOUSE)
    assert test.rule_set == HOUSE
    assert dpg.is_item_shown("county_rule_controls")
    app._on_rules_apply(None, None, HOUSE)
    for _ in range(3):
        app.run_frame()
    assert app._rules_active == HOUSE
    assert dpg.get_value(app._rule_enabled) is True
    assert app._visuals.is_shown("compliance")
    assert app._rule_set_run().key == HOUSE
    preset, _ = read_preset(
        tmp_path / "presets" / "rules_house_North_Carolina_Simplified.toml")
    assert preset["rule_set"]["active"] == HOUSE
    assert preset["county_rule"]["enabled"] is True

    # Applying Wasserman replaces it: one rule set at a time.
    _apply(app)
    assert app._rules_active == WASSERMAN
    assert dpg.get_value(app._rule_enabled) is False
    assert dpg.get_value(app._wass_enabled) is True
    app._on_clear_rule_set()
    assert app._rules_active == "none"


# ── The compliance card ─────────────────────────────────────────────────────

def _card(app) -> list[list[str]]:
    """The card's rows as [PASS/FAIL, rule, measurement]."""
    rows = []
    for row in dpg.get_item_children("compliance_table", 1):
        cells = dpg.get_item_children(row, 1)
        # Two cells a row: a tooltip must not take a column of its own.
        assert [dpg.get_item_type(c).split("::")[1] for c in cells] == [
            "mvGroup", "mvGroup"]
        mark = dpg.get_item_children(cells[0], 1)[0]
        rule, value = dpg.get_item_children(cells[1], 1)
        rows.append([str(dpg.get_value(i)) for i in (mark, rule, value)])
    return rows


def test_a_run_fills_the_compliance_card(rules):
    app = rules
    _apply(app)
    dpg.configure_item("popup_rules_wasserman", show=False)
    dpg.set_value(app._iterations, 300)
    dpg.set_value(app._seed, 3)
    app._on_run()
    assert _pump(app, lambda: app.state.status in (
        AlgorithmStatus.COMPLETED, AlgorithmStatus.ERROR), 300)
    assert app.state.status is AlgorithmStatus.COMPLETED, app.state.error_message
    for _ in range(5):
        app.run_frame()

    report = app.state.compliance
    assert isinstance(report, ComplianceReport) and report.rule_set == WASSERMAN
    rows = _card(app)
    assert [r[1] for r in rows] == ["Rule 1: whole units", "Rule 2: population",
                                    "Rule 3: whole districts",
                                    "Rule 4: county splits"]
    assert [r[0] for r in rows] == ["PASS" if c.passed else "FAIL"
                                    for c in report.checks]
    assert rows[0][0] == "PASS"
    assert dpg.get_value(app._compliance_title).startswith(
        "Least perimeter (Wasserman): ")
    # A geographic map: the perimeter is in map units, not km.
    assert dpg.get_value(app._compliance_perimeter).endswith("map units")
    # The compliant start carved the two required districts.
    carved = dpg.get_value(app._compliance_carved)
    assert carved.startswith("Compliant start carved 2 whole district(s)")
    assert "in 183" in carved and "in 119" in carved
    # The staged start reached the rule's 0.1% by the end.
    assert app.state.active_pop_tolerance == pytest.approx(0.001)

    # Whatever the tracker kept passes every rule.
    best = app.state.best_compliant_assignment
    if best is not None:
        ev = app.runner.compliance_evaluator(app._rule_set_run(), K)
        assert ev.evaluate(best).all_pass
    else:
        assert "none yet" in dpg.get_value(app._compliance_best)
        assert not dpg.get_item_configuration(
            app._compliance_revert_btn)["enabled"]


def test_revert_and_save_the_best_compliant_plan(rules, tmp_path):
    """The card's Revert and Save, and File > Save Best Compliant Plan, with
    a plan put where the run's tracker puts one."""
    app = rules
    _apply(app)
    from mosaic.recom.partition import create_compliant_partition

    r = app.runner
    plan = create_compliant_partition(r.graph, r.populations, K, 0.001,
                                      r.county_array, seed=2).assignment
    rs = app._rule_set_run()
    report = r.compliance_evaluator(rs, K).evaluate(plan, 42)
    app.state.update(num_districts=K, best_compliant_assignment=plan.copy(),
                     best_compliant_iteration=42,
                     best_compliant_value=report.perimeter,
                     best_compliant_report=report, best_compliant_score=1.0,
                     status=AlgorithmStatus.IDLE)
    for _ in range(3):
        app.run_frame()
    assert dpg.get_value(app._compliance_best) == (
        f"Best compliant plan: iteration 42, total perimeter "
        f"{report.perimeter_km:,.1f} map units.")
    assert dpg.get_item_configuration(app._compliance_revert_btn)["enabled"]
    assert dpg.get_item_configuration(app._compliance_save_btn)["enabled"]
    assert dpg.get_item_configuration(app._file_save_compliant_item)["enabled"]

    app._on_revert_best_compliant()
    for _ in range(3):
        app.run_frame()
    np.testing.assert_array_equal(app.state.current_assignment, plan)
    assert app.state.current_iteration == 42
    assert "Reverted to best compliant" in app.state.status_message

    app._on_save_best_compliant()
    out = list((tmp_path / "data" / "output").glob("assignments_compliant_*.csv"))
    assert len(out) == 1
    with out[0].open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    assert len(body) == len(plan)
    district = header.index("district")
    labels = [row[district] for row in body]
    # Same partition as the plan, whatever the labels.
    pairs = set(zip(labels, plan.tolist()))
    assert len(pairs) == len(set(labels)) == len(set(plan.tolist())) == K
