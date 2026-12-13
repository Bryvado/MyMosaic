"""Thread-safe shared state for algorithm ↔ GUI communication."""

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from mosaic.county_rule import CountyRuleConfig
from mosaic.history import RunHistory
from mosaic.recom.annealing import AnnealingConfig
from mosaic.rules import RuleSetRun
from mosaic.scoring.score import ScoreConfig


class AlgorithmStatus(Enum):
    IDLE = "idle"
    LOADING = "loading"
    BUILDING_GRAPH = "building_graph"
    PARTITIONING = "partitioning"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class SharedState:
    """
    Thread-safe container for state shared between algorithm and GUI.
    Algorithm thread writes; GUI thread reads via the public methods.
    """
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # Status
    status: AlgorithmStatus = AlgorithmStatus.IDLE
    status_message: str = ""
    error_message: str = ""

    # Loaded data
    num_precincts: int = 0
    total_population: int = 0
    shapefile_path: str = ""

    # Run parameters (set by GUI before run)
    num_districts: int = 0
    pop_tolerance: float = 0.025
    # Tolerance Ratchet: "off" | "standard" | "strict". Drifts the active
    # population tolerance down toward a floor over the back of the run; only
    # tightens when the map already satisfies the lower bound (see runner).
    tolerance_ratchet_mode: str = "off"
    # Live tolerance after ratchet tightening (== pop_tolerance when off).
    active_pop_tolerance: float = 0.025
    max_iterations: int = 5000
    seed: Optional[int] = None

    # Score config (set by GUI before run)
    score_config: ScoreConfig = field(default_factory=ScoreConfig)
    # A config the interface wants the running chain to switch to. The run
    # takes it at the top of an iteration, re-scores on the new weights and
    # carries on; see AlgorithmRunner.run_algorithm. None = nothing pending.
    pending_score_config: Optional[ScoreConfig] = None
    # How many times the running chain has been reweighted. A reweighted run is
    # no longer reproducible from its seed, so this is worth showing.
    reweight_count: int = 0

    # Annealing config (set by GUI before run)
    annealing_config: AnnealingConfig = field(default_factory=AnnealingConfig)

    # Re-anchored weights (mosaic.reanchor): "off" | "level" | "influence".
    # A schedule like the Tolerance Ratchet, frozen at run start. Off means
    # the chain accepts proposals on the weights the user set, which is what
    # it has always done.
    reanchor_mode: str = "off"
    reanchor_gamma: float = 1.0        # how much of the correction to take
    reanchor_clamp: float = 4.0        # band around the user's own weights
    reanchor_damping: float = 0.5      # share of the way there, in log space

    # Texas House county rule (mosaic.county_rule). Frozen at run start. Off
    # means the run never builds the tally and nothing below is touched.
    county_rule: CountyRuleConfig = field(default_factory=CountyRuleConfig)
    # Its live readout: phase ("" while off), the current plan's violation
    # count, the ratchet's cap (None in Free), proposals refused so far, and
    # the best plan's count (None until the best plan is ranked on it).
    rule_phase: str = ""
    rule_V: int = 0
    rule_cap: Optional[int] = None
    rule_limit: Optional[int] = None     # cap + slack; None in Free
    rule_ramp_iter: Optional[int] = None
    rule_lock_iter: Optional[int] = None
    rule_legal: Optional[float] = None       # the legal variation v the classes use
    # Exact fit counties the run's tolerance cannot divide into any N in F.
    rule_unreachable: tuple = ()
    # Repair moves (tried, valid, accepted) over the last 10,000 iterations.
    rule_repairs: tuple = (0, 0, 0)
    rule_rejects: int = 0
    best_rule_V: Optional[int] = None
    # {phase: {"V": ..., "iteration": ...}} at the end of each phase.
    rule_report: dict = field(default_factory=dict)

    # Rule set (mosaic.rules): what the active rule set asks of a run, set by
    # the interface before a run. None means no rule set is active, and then
    # a run does nothing differently.
    rule_set: Optional[RuleSetRun] = None
    # Its live readout. ``compliance`` is the current plan's report
    # (mosaic.rules.compliance.ComplianceReport). ``carved_districts`` lists
    # the (district, county) pairs the compliant start carved inside
    # counties, and ``carve_skipped`` the counties it could not. The best
    # compliant plan is the best plan that passes every rule, kept apart from
    # the best-scoring plan; its value is a perimeter (Wasserman) or a score
    # (House).
    compliance: object = None
    carved_districts: tuple = ()
    carve_skipped: tuple = ()
    best_compliant_assignment: Optional[np.ndarray] = None
    best_compliant_iteration: int = 0
    best_compliant_value: Optional[float] = None
    best_compliant_report: object = None
    # The best compliant plan's own score, breakdown and cut edges under the
    # weights in force, so reverting to it shows its numbers.
    best_compliant_score: float = 0.0
    best_compliant_breakdown: dict = field(default_factory=dict)
    best_compliant_cut_edges: int = 0

    # Run progress
    current_iteration: int = 0
    successful_steps: int = 0
    current_flip_rate: float = 0.0   # live flip probability from the ramp curve
    start_time: float = 0.0
    end_time: float = 0.0

    # Current plan
    current_assignment: Optional[np.ndarray] = None
    current_score: float = float("inf")   # weighted total
    current_cut_edges: int = 0            # raw count

    # Best plan seen
    best_assignment: Optional[np.ndarray] = None
    best_score: float = float("inf")
    best_iteration: int = 0
    best_cut_edges: int = 0
    best_temperature: float = 0.0

    # Annealing runtime
    current_temperature: float = 0.0
    accepted_worse: int = 0
    rejected_worse: int = 0

    # Plot histories: bounded and decimating (see mosaic.history). Replaces the
    # ~45 per-iteration lists, which grew without limit.
    history: RunHistory = field(default_factory=RunHistory)
    # Run-constant opportunity targets ({group: {target, feasible, ceiling}}),
    # published once at run start. Display only; never updated per iteration.
    opportunity_targets: dict = field(default_factory=dict)
    # Groups the shapefile supplied a column for, plus non-blocking validation
    # warnings about that selection.
    race_groups_provided: list = field(default_factory=list)
    race_warnings: list = field(default_factory=list)
    # {score_id: bool} -- whether each demographic score has anything to measure
    # in this state. All three return their BEST value when they do not (no
    # applicable group, no adjacency mass, no cores), so a missing entry must
    # read as "not applicable" rather than as a top score. Set at run start.
    race_score_applicable: dict = field(default_factory=dict)

    # Score breakdown: metric name → % of total weighted score (updated by runner)
    score_breakdown: dict = field(default_factory=dict)
    best_score_breakdown: dict = field(default_factory=dict)
    # The newest closed collinearity epoch (mosaic.collinearity.EpochReport),
    # or None before the first one. What the Visuals card draws: the
    # correlations between the goals and each one's influence share. Replaced
    # whole, never mutated, so a reader needs only one lock acquisition.
    collinearity: object = None

    # Map state
    gdf_ready: bool = False                 # pulsed True by runner after full load completes
    shp_inspect_ready: bool = False         # pulsed True by runner after inspection completes
    initial_assignment: Optional[np.ndarray] = None  # frozen after first partition
    map_needs_update: bool = False          # pulsed True by runner on interval
    map_render_interval: float = 0.75       # seconds between map renders
    # Geographic renumbering: (k,) 1-indexed label per stable color index, or
    # None for the default stable_index+1 numbering. Label-only -- colors are
    # unaffected. Set by Debug > Renumber; cleared on each new run.
    district_label_map: Optional[np.ndarray] = None

    # County-edge bias (set by GUI before run)
    county_bias_enabled: bool = False
    county_bias: float = 5.0

    # Starting plan: uploaded or captured initial assignment that replaces the
    # recursive-bipartition default. None = use default.
    hot_start_assignment: Optional[np.ndarray] = None
    hot_start_filename: str = ""
    hot_start_locked_districts: tuple[int, ...] = ()
    # Locks belonging to the displayed run, independent of the next starting plan.
    run_locked_districts: tuple[int, ...] = ()

    # n=3 ReCom mix probability. 0.0 = pure n=2 (~0 dispatch overhead, mass-generate mode).
    # 0.05 default helps the chain escape local minima at ~5-7% wall-time cost.
    # Set by GUI before run; frozen at run start to keep dispatch zero-overhead at 0.
    n3_probability: float = 0.05
    tree_mode: str = "compiled"  # standard or fast tree randomization
    # Per-stage attempt cap for n=3 cuts. Bench showed 20 is the sweet spot.
    n3_max_attempts_per_stage: int = 20

    # Polish flips: single-precinct boundary moves whose per-step probability
    # follows a two-piece logistic ramp pinned to 5% at the start, 50% at the
    # midpoint, and 85% at the end. Off by default; runner dispatch short-
    # circuits when disabled so the RNG sequence stays byte-identical to a
    # pure-ReCom run.
    flip_enabled: bool = False
    # Progress (0-1) at which the flip rate crosses 50%. User-adjustable; the
    # 5%-start / 85%-end anchors hold regardless.
    flip_midpoint: float = 0.835

    # Control flags
    should_stop: bool = False
    should_pause: bool = False
    pause_time: float = 0.0      # wall-clock time when pause began (0 = not paused)

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def get(self, *fields) -> tuple:
        with self._lock:
            return tuple(getattr(self, f) for f in fields)

    def get_all(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "status_message": self.status_message,
                "error_message": self.error_message,
                "num_precincts": self.num_precincts,
                "total_population": self.total_population,
                "num_districts": self.num_districts,
                "pop_tolerance": self.pop_tolerance,
                "max_iterations": self.max_iterations,
                "current_iteration": self.current_iteration,
                "successful_steps": self.successful_steps,
                "current_flip_rate": self.current_flip_rate,
                "current_score": self.current_score,
                "current_cut_edges": self.current_cut_edges,
                "best_score": self.best_score,
                "best_iteration": self.best_iteration,
                "current_temperature": self.current_temperature,
                "accepted_worse": self.accepted_worse,
                "rejected_worse": self.rejected_worse,
                "gdf_ready": self.gdf_ready,
                "shp_inspect_ready": self.shp_inspect_ready,
            }

    def reset_run(self) -> None:
        with self._lock:
            self.current_iteration = 0
            self.successful_steps = 0
            self.current_flip_rate = 0.0
            self.current_score = float("inf")
            self.current_cut_edges = 0
            self.best_score = float("inf")
            self.best_iteration = 0
            self.best_assignment = None
            self.best_cut_edges = 0
            self.best_temperature = 0.0
            self.current_assignment = None
            self.current_temperature = 0.0
            self.accepted_worse = 0
            self.rejected_worse = 0
            self.history.reset()
            self.pending_score_config = None
            self.reweight_count = 0
            self.opportunity_targets = {}
            self.race_score_applicable = {}
            self.score_breakdown = {}
            self.best_score_breakdown = {}
            self.collinearity = None
            self.rule_phase = ""
            self.rule_V = 0
            self.rule_cap = None
            self.rule_limit = None
            self.rule_ramp_iter = None
            self.rule_lock_iter = None
            self.rule_legal = None
            self.rule_unreachable = ()
            self.rule_repairs = (0, 0, 0)
            self.rule_rejects = 0
            self.best_rule_V = None
            self.rule_report = {}
            self.compliance = None
            self.carved_districts = ()
            self.carve_skipped = ()
            self.best_compliant_assignment = None
            self.best_compliant_iteration = 0
            self.best_compliant_value = None
            self.best_compliant_report = None
            self.best_compliant_score = 0.0
            self.best_compliant_breakdown = {}
            self.best_compliant_cut_edges = 0
            self.initial_assignment = None
            self.run_locked_districts = ()
            self.district_label_map = None
            # Note: hot_start_assignment is intentionally NOT cleared here -- it
            # persists across run resets so the user can re-run from the same
            # uploaded plan. The GUI clears it on shapefile change.
            self.map_needs_update = False
            self.shp_inspect_ready = False
            self.should_stop = False
            self.should_pause = False
            self.pause_time = 0.0
            self.error_message = ""
            self.start_time = 0.0
            self.end_time = 0.0

    def take_control(self) -> tuple[bool, bool, Optional[ScoreConfig]]:
        """The stop flag, the pause flag and any pending reweight, at once.

        One acquisition for all three, because the run asks for them together
        at the top of every iteration. The pending config is handed over and
        cleared, so a reweight is applied exactly once however often this is
        called.
        """
        with self._lock:
            pending = self.pending_score_config
            self.pending_score_config = None
            return self.should_stop, self.should_pause, pending

    def request_reweight(self, score_config: ScoreConfig) -> None:
        """Ask the running chain to switch to ``score_config``.

        Replaces anything not yet taken: only the newest config matters, which
        is what lets the interface publish on every edit.
        """
        with self._lock:
            self.pending_score_config = score_config

    def request_stop(self) -> None:
        with self._lock:
            self.should_stop = True

    def request_pause(self) -> None:
        with self._lock:
            self.should_pause = True

    def request_resume(self) -> None:
        with self._lock:
            self.should_pause = False

    def check_should_stop(self) -> bool:
        with self._lock:
            return self.should_stop

    def check_should_pause(self) -> bool:
        with self._lock:
            return self.should_pause
