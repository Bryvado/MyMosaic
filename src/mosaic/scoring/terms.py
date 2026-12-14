"""The optimizer's terms: one place that says what the plan total is made of.

``score_plan`` builds ``PlanScore.total`` as a sum of ``weight * penalty`` and
then throws the terms away: ``PlanScore`` keeps the raw metric values, which
for six of the scores are not the penalty that was charged. Mean-Median,
Efficiency Gap and Partisan Bias store a signed statistic and are charged a
distance from their aim; Expected Seats keeps both; Chance of Majority and the
Hinge store a probability and are charged its shortfall raised to 1.5.

Three places had each re-derived that arithmetic from the stored value: the
Score Contributors panel, the Goals calibration, and now the collinearity log.
``plan_terms`` is the one derivation they share, so a change to how a penalty
is charged cannot leave two of the three behind.

A term is reported only when its weight is non-zero. That is not tidiness:
``score_plan`` skips an unweighted score's computation altogether and leaves a
meaningless 0 in its ``PlanScore`` field, so a term at weight 0 has no penalty
to report.

Nothing here imports Dear PyGui and nothing here changes scoring math: every
penalty is either read straight off ``PlanScore`` or derived from it by the
arithmetic ``score_plan`` itself used.
"""

from __future__ import annotations

from dataclasses import dataclass

from mosaic.scoring.partisan import shortfall_penalty


@dataclass(frozen=True)
class Term:
    """One score's share of the total.

    ``key`` is the ``ScoreConfig`` weight field without its ``weight_``
    prefix, which is the name the CSV columns and the history series use.
    ``label`` is the wording the interface already shows for the score.
    """

    key: str
    label: str
    weight: float
    penalty: float

    @property
    def contribution(self) -> float:
        """What this term adds to ``PlanScore.total``."""
        return self.weight * self.penalty


def directional_penalty(raw: float, mode: str, bound: float,
                        quadratic: bool) -> float:
    """The penalty ``score_plan`` charges for one directional metric.

    Mean-Median, Efficiency Gap and Partisan Bias keep only their signed raw
    value. The penalty is a distance in [0, 1] from the aim the mode names --
    symmetry in "fair", one party's bound in the two "favor" modes -- squared
    when the quadratic option is on, and scaled to 100.
    """
    if mode == "favor_dem":
        d = max(0.0, min(1.0, (raw + bound) / (2.0 * bound)))
    elif mode == "favor_rep":
        d = max(0.0, min(1.0, (bound - raw) / (2.0 * bound)))
    else:
        d = min(1.0, abs(raw) / bound)
    return (d * d if quadratic else d) * 100.0


def _shortfall(p: float) -> float:
    """A probability charged as its shortfall, the form score_plan uses for
    Chance of Majority and the Hinge -- the same function, so the two cannot
    drift apart. Its base is clamped at zero; see
    ``partisan.shortfall_penalty``."""
    return shortfall_penalty(p)


# (key, label, weight field, how to read the penalty off a PlanScore).
#
# The order is the order the Score Contributors breakdown has always emitted,
# and it is fixed: the collinearity CSV's columns and the covariance matrix's
# rows are addressed by position within it.
_TERMS: tuple[tuple[str, str, str, object], ...] = (
    ("cut_edges", "Cut Edges", "weight_cut_edges",
     lambda ps, cfg: float(ps.cut_edges)),
    ("county_excess", "Excess Splits", "weight_county_excess",
     lambda ps, cfg: ps.county_excess_score),
    ("county_unified", "Single-County Districts", "weight_county_unified",
     lambda ps, cfg: ps.county_unified_score),
    ("holistic_splitting", "County Congruence", "weight_holistic_splitting",
     lambda ps, cfg: ps.holistic_splitting),
    ("polsby_popper", "Polsby-Popper", "weight_polsby_popper",
     lambda ps, cfg: ps.polsby_popper),
    ("reock", "Reock", "weight_reock",
     lambda ps, cfg: ps.reock),
    ("holistic_compactness", "Compactness", "weight_holistic_compactness",
     lambda ps, cfg: ps.holistic_compactness),
    ("pop_deviation", "Population Deviation", "weight_pop_deviation",
     lambda ps, cfg: ps.pop_deviation),
    ("alignment", "Plan Continuity", "weight_alignment",
     lambda ps, cfg: ps.alignment),
    ("mean_median", "Mean-Median", "weight_mean_median",
     lambda ps, cfg: directional_penalty(
         ps.mean_median, cfg.mm_mode, cfg.mm_bound,
         cfg.partisan_quadratic_penalty)),
    ("efficiency_gap", "Efficiency Gap", "weight_efficiency_gap",
     lambda ps, cfg: directional_penalty(
         ps.efficiency_gap, cfg.eg_mode, cfg.eg_bound,
         cfg.partisan_quadratic_penalty)),
    ("dem_seats", "Dem Seats", "weight_dem_seats",
     lambda ps, cfg: ps.dem_seats_penalty),
    ("partisan_bias", "Partisan Bias", "weight_partisan_bias",
     lambda ps, cfg: directional_penalty(
         ps.partisan_bias, cfg.pbias_mode, cfg.pbias_bound,
         cfg.partisan_quadratic_penalty)),
    ("partisan_gini", "Partisan Gini", "weight_partisan_gini",
     lambda ps, cfg: ps.partisan_gini),
    ("holistic_proportionality", "Proportionality",
     "weight_holistic_proportionality",
     lambda ps, cfg: ps.holistic_proportionality),
    ("holistic_competitiveness", "Competitiveness",
     "weight_holistic_competitiveness",
     lambda ps, cfg: ps.holistic_competitiveness),
    ("majority_chance_dem", "D Majority", "weight_majority_chance_dem",
     lambda ps, cfg: _shortfall(ps.majority_chance_dem)),
    ("majority_chance_rep", "R Majority", "weight_majority_chance_rep",
     lambda ps, cfg: _shortfall(ps.majority_chance_rep)),
    ("hinge", "Partisan Hinge", "weight_hinge",
     lambda ps, cfg: _shortfall(ps.hinge_chance)),
    ("representation", "Electoral Opportunity", "weight_representation",
     lambda ps, cfg: ps.representation),
    ("minority_cohesion", "Neighborhood Severance", "weight_minority_cohesion",
     lambda ps, cfg: ps.minority_cohesion),
    ("community_congruence", "Community Dispersion",
     "weight_community_congruence",
     lambda ps, cfg: ps.community_congruence),
    # Appended, not grouped with the shape scores: positions are addressed.
    ("total_perimeter", "Total Perimeter", "weight_total_perimeter",
     lambda ps, cfg: ps.total_perimeter_penalty),
    # Wasserman rules: appended, like every term after the first twenty-two,
    # because the order is addressed by position.
    ("wasserman_splits", "Wasserman: County Splits", "weight_wasserman_splits",
     lambda ps, cfg: ps.wasserman_splits_score),
    ("wasserman_shortfall", "Wasserman: Whole Districts",
     "weight_wasserman_shortfall",
     lambda ps, cfg: ps.wasserman_shortfall_score),
    # Rule 5, apart from rule 4: sub-unit pieces over their minimum districts.
    ("wasserman_subunits", "Wasserman: Sub-unit Splits",
     "weight_wasserman_subunits",
     lambda ps, cfg: ps.wasserman_subunit_score),
)

# Every term key, in the fixed order. Nothing a run records may depend on
# which scores a particular run switched on, so the series and column names
# are enumerated from here rather than from one run's configuration.
TERM_KEYS: tuple[str, ...] = tuple(key for key, *_rest in _TERMS)
TERM_LABELS: dict[str, str] = {key: label for key, label, *_rest in _TERMS}
# A second, shorter name per term, for a chart axis a full label does not fit:
# the correlation heatmap needs all twenty-two on one axis of a docked card.
# Display only; nothing addresses a term by this.
TERM_SHORT: dict[str, str] = {
    "cut_edges": "Cuts",
    "county_excess": "Excess",
    "county_unified": "Unified",
    "holistic_splitting": "Counties",
    "polsby_popper": "P-P",
    "reock": "Reock",
    "holistic_compactness": "Compact",
    "pop_deviation": "Pop dev",
    "alignment": "Continuity",
    "mean_median": "M-M",
    "efficiency_gap": "EG",
    "dem_seats": "Seats",
    "partisan_bias": "Bias",
    "partisan_gini": "Gini",
    "holistic_proportionality": "Proportion",
    "holistic_competitiveness": "Compete",
    "majority_chance_dem": "D maj",
    "majority_chance_rep": "R maj",
    "hinge": "Hinge",
    "representation": "Opportunity",
    "minority_cohesion": "Severance",
    "community_congruence": "Dispersion",
    "total_perimeter": "Perimeter",
    "wasserman_splits": "W splits",
    "wasserman_shortfall": "W whole",
    "wasserman_subunits": "W cities",
}
# key -> the ScoreConfig field that switches the term on.
TERM_WEIGHT_FIELD: dict[str, str] = {key: field
                                     for key, _label, field, _read in _TERMS}
_READ: dict[str, object] = {key: read for key, _label, _field, read in _TERMS}


def plan_terms(ps, cfg) -> tuple[Term, ...]:
    """Every score with a non-zero weight, in the fixed order.

    The penalty is the unweighted number the optimizer charged, so
    ``sum(t.contribution for t in plan_terms(ps, cfg)) == ps.total`` up to
    floating-point association.
    """
    out: list[Term] = []
    for key, label, field, read in _TERMS:
        weight = float(getattr(cfg, field, 0.0) or 0.0)
        if weight:
            out.append(Term(key, label, weight, float(read(ps, cfg))))
    return tuple(out)


def term_weights(cfg) -> dict[str, float]:
    """The non-zero weights, by term key, in the fixed order."""
    out = {}
    for key, _label, field, _read in _TERMS:
        weight = float(getattr(cfg, field, 0.0) or 0.0)
        if weight:
            out[key] = weight
    return out


def with_weights(cfg, weights: dict[str, float]):
    """A copy of ``cfg`` with the named terms' weights replaced.

    Only weights change, which is what lets a re-anchored run skip the whole
    of ``_prepare_scoring``: nothing a score needs to be computed depends on
    how much the total charges for it. A key the configuration does not know
    is a programming error, not a silent no-op.
    """
    from dataclasses import replace

    fields = {}
    for key, value in weights.items():
        field = TERM_WEIGHT_FIELD.get(key)
        if field is None:
            raise ValueError(f"not a score term: {key}")
        fields[field] = float(value)
    return replace(cfg, **fields)


def readers(keys) -> tuple:
    """The penalty readers for ``keys``, in that order.

    For the hot loop: resolving the names once per run and calling the
    functions per proposal, rather than walking the whole table twice an
    iteration. Unlike ``plan_terms`` these ignore the weights -- the caller
    has already decided which terms it is following, and a term's penalty
    does not depend on what the total charges for it.
    """
    out = []
    for key in keys:
        read = _READ.get(key)
        if read is None:
            raise ValueError(f"not a score term: {key}")
        out.append(read)
    return tuple(out)


def penalties(ps, cfg, reads) -> list[float]:
    """The unweighted penalties for the terms ``reads`` was built from."""
    return [float(read(ps, cfg)) for read in reads]
