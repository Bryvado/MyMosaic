"""Wasserman rule 5 in the real window: the Shapefile Setup pickers, the rule
set dialog's rule 5 rows, Apply, the score row's own rule 5 weight, a run's
compliance card, and that nothing of it shows without a sub-unit column.

The shared window has the North Carolina sample loaded (see
test_rules_gui). Loading a second file would change the map every later
module sees, so the sub-unit column is put on the runner the way
complete_load stores it, from a precinct-group code with every fourth group
"none", and taken off again afterwards.
"""

from __future__ import annotations

from dataclasses import replace

import dearpygui.dearpygui as dpg
import numpy as np
import pytest
import test_rules_gui as RG

from mosaic.gui.state import AlgorithmStatus
from mosaic.presets import read_preset
from mosaic.rules import WASSERMAN
from mosaic.rules import guided as GU
from mosaic.scoring.subunit_splits import parse_subunits

# The Rules tests' window fixtures and helpers.
loaded = RG.loaded
rules = RG.rules
_apply, _card, _pump, _tested = RG._apply, RG._card, RG._pump, RG._tested


@pytest.fixture
def places(rules):
    app = rules
    r = app.runner
    group = r.gdf["GEOID20"].astype(str).str[:8].values
    _codes, inv = np.unique(group, return_inverse=True)
    values = np.where(inv % 4 == 0, "none", group)
    names = np.array(["Town " + v if v != "none" else "" for v in values],
                     dtype=object)
    ids, labels = parse_subunits(values, names)
    saved_cfg = app._loaded_config
    r.subunit_array, r.subunit_none, r.subunit_names = ids, ids < 0, labels
    app._loaded_config = replace(saved_cfg, subunit_col="PLACE",
                                 subunit_name_col="place_nm")
    app._scores_sig = None
    yield app
    r.subunit_array = r.subunit_none = r.subunit_names = None
    app._loaded_config = saved_cfg
    app._scores_sig = None
    app._rules_fill_columns()
    for _ in range(2):
        app.run_frame()


def test_shapefile_setup_has_the_sub_unit_pickers_below_county(app):
    d = app._shp_dialog
    order = [dpg.get_item_alias(i) or i for i in (
        d._county_combo, d._subunit_combo, d._subunit_name_combo)]
    assert all(dpg.does_item_exist(i) for i in order)
    # Below County in the dialog: created after it, in the Optional section.
    assert d._county_combo < d._subunit_combo < d._subunit_name_combo
    assert dpg.get_value(d._subunit_combo) == "(none)"


def test_without_a_sub_unit_column_nothing_of_rule_5_shows(rules):
    app = rules
    assert app.runner.subunit_array is None
    app._open_rules_dialog(WASSERMAN)
    test = _tested(app)
    w = app._rules_w[WASSERMAN]
    assert not dpg.is_item_shown(w["sub_row"])
    assert not dpg.is_item_shown(w["sub_bias_row"])
    assert test.n_subunits == 0
    assert "Rule 5" not in dpg.get_value(w["statewide"])
    for _ in range(2):
        app.run_frame()
    assert all(not dpg.is_item_shown(g) for g in app._subunit_weight_groups)
    # The run's score has no rule 5 term, whatever its slider says.
    dpg.set_value(app._wass_enabled, True)
    assert app._build_score_config().weight_wasserman_subunits == 0.0
    dpg.set_value(app._wass_enabled, False)


def test_guided_rule_5_settings_and_apply(places, tmp_path):
    app = places
    w = app._rules_w[WASSERMAN]
    app._open_rules_dialog(WASSERMAN)
    test = _tested(app)
    assert dpg.is_item_shown(w["sub_row"]) and dpg.is_item_shown(w["sub_bias_row"])
    assert "column 'PLACE'" in dpg.get_value(w["sub_col_note"])
    # The test's rule 5 part.
    assert test.n_subunits == len(app.runner.subunit_names)
    assert test.n_pieces >= test.n_subunits
    assert 0.0 < test.subunit_cross_share < 1.0
    assert "Rule 5:" in dpg.get_value(w["statewide"])
    # Guided: a third of the county weight; the bias at or below County's.
    wass = int(dpg.get_value(w["wass_weight"]))
    assert dpg.get_value(w["sub_weight"]) == pytest.approx(GU.subunit_weight(wass))
    assert 1 <= dpg.get_value(w["sub_bias"]) <= dpg.get_value(w["bias"])
    assert dpg.get_value(w["sub_bias"]) == GU.subunit_bias(
        test.subunit_cross_share, int(dpg.get_value(w["bias"])))
    assert dpg.get_value(w["rule5_allowed"]) == 0
    # The county weight moves rule 5's with it.
    dpg.set_value(w["wass_weight"], 9)
    app._on_rules_number(w["wass_weight"], 9, "wass_weight")
    assert dpg.get_value(w["sub_weight"]) == pytest.approx(3.0)

    dpg.set_value(w["sub_weight"], 1.25)
    dpg.set_value(w["sub_bias"], 2)
    dpg.set_value(w["rule5_allowed"], 4)
    dpg.set_value(w["recal"], False)
    app._on_rules_apply(None, None, WASSERMAN)
    for _ in range(3):
        app.run_frame()
    assert dpg.get_value(app._w_wasserman_subunits) == pytest.approx(1.25)
    assert all(dpg.is_item_shown(g) for g in app._subunit_weight_groups)
    cfg = app._build_score_config()
    assert cfg.weight_wasserman_subunits == pytest.approx(1.25)
    rs = app._rule_set_run()
    assert (rs.subunit_bias, rs.rule5_allowed) == (2.0, 4)
    preset, _warn = read_preset(app._rules_last_preset)
    assert preset["wasserman_rules"]["weight_subunits"] == pytest.approx(1.25)
    assert (preset["rule_set"]["subunit_bias"],
            preset["rule_set"]["rule5_allowed"]) == (2, 4)


def test_a_run_shows_rule_5_on_the_card_and_in_the_breakdown(places):
    app = places
    _apply(app)
    dpg.configure_item("popup_rules_wasserman", show=False)
    dpg.set_value(app._iterations, 200)
    dpg.set_value(app._seed, 5)
    app._on_run()
    assert _pump(app, lambda: app.state.status in (
        AlgorithmStatus.COMPLETED, AlgorithmStatus.ERROR), 300)
    assert app.state.status is AlgorithmStatus.COMPLETED, app.state.error_message
    for _ in range(5):
        app.run_frame()
    report = app.state.compliance
    rows = _card(app)
    assert [r[1] for r in rows][-1] == "Rule 5: sub-units"
    assert report.subunit_excess is not None
    assert rows[-1][2].startswith(f"{report.subunit_splits} split piece(s), "
                                  f"excess {report.subunit_excess} (allowed 0)")
    assert len(report.subunit_worst) <= 5
    assert all(n.startswith("Town ") for n, *_r in report.subunit_worst)
    # Rule 5 is a contributor of its own, apart from rule 4.
    bd = app.state.score_breakdown
    assert "Wasserman: Excess Splits" not in bd
    if report.subunit_excess:
        assert bd["Wasserman: Sub-unit Splits"] > 0
