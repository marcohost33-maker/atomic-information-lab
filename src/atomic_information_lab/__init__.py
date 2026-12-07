"""atomic-information-lab: exact value-of-information and optional stopping in a
synthetic discrete two-state measurement model.

Research reference only. No hardware access, no instrument calibration, no
quantum or atomic-physics validation claim.
"""

from .estimation import estimator_calibration, fit_mle
from .gaussian import (
    GAUSSIAN_SCOPE,
    GaussianAction,
    GaussianModel,
    GaussianObjective,
    GaussianPlan,
    lookahead_plan,
    solve_gaussian,
)
from .hybrid import (
    HYBRID_SCOPE,
    PARTICLE_SCOPE,
    HybridModel,
    HybridSession,
    HybridTrace,
    exact_filter,
    fixed_lag_initial,
    particle_filter,
    simulate_session,
)
from .identifiability import (
    Calibration,
    Design,
    design_pareto,
    design_search,
    discrimination,
    identifiability,
)
from .likelihood_profile import ParameterProfile, profile_likelihood, profile_report
from .metrics import PolicyProfile, policy_profile
from .model import (
    DEFAULT_ACTIONS,
    DEFAULT_HYPOTHESIS,
    STOP,
    TWO_HYPOTHESES,
    Action,
    Hypothesis,
    Objective,
    Problem,
)
from .paired import (
    PairedDifference,
    PredictiveCheck,
    holm,
    paired_brier,
    paired_difference,
    predictive_check,
    stream_seed,
)
from .planner import (
    MAX_HORIZON,
    TIE_TOL,
    Decision,
    PolicyStats,
    best_open_loop,
    evaluate_policy,
    greedy_policy,
    nominal_policy,
    open_loop_value,
    optimal_policy,
    solve,
)
from .retention import (
    RETENTION_MODES,
    RetentionResult,
    best_deterministic_retention,
    best_open_loop_retention,
    lagrangian_policy,
    pathwise_policy,
    retention_profile,
    solve_retention,
)

__version__ = "0.1.0"

__all__ = [
    "Action",
    "Hypothesis",
    "Objective",
    "Problem",
    "DEFAULT_ACTIONS",
    "DEFAULT_HYPOTHESIS",
    "TWO_HYPOTHESES",
    "STOP",
    "MAX_HORIZON",
    "TIE_TOL",
    "Decision",
    "PolicyStats",
    "solve",
    "evaluate_policy",
    "optimal_policy",
    "greedy_policy",
    "open_loop_value",
    "best_open_loop",
    "nominal_policy",
    "RETENTION_MODES",
    "RetentionResult",
    "solve_retention",
    "pathwise_policy",
    "lagrangian_policy",
    "retention_profile",
    "best_open_loop_retention",
    "best_deterministic_retention",
    "Calibration",
    "Design",
    "identifiability",
    "discrimination",
    "design_search",
    "design_pareto",
    "PolicyProfile",
    "policy_profile",
    "estimator_calibration",
    "fit_mle",
    "ParameterProfile",
    "profile_likelihood",
    "profile_report",
    "GAUSSIAN_SCOPE",
    "GaussianAction",
    "GaussianModel",
    "GaussianObjective",
    "GaussianPlan",
    "solve_gaussian",
    "lookahead_plan",
    "HYBRID_SCOPE",
    "PARTICLE_SCOPE",
    "HybridModel",
    "HybridSession",
    "HybridTrace",
    "simulate_session",
    "exact_filter",
    "particle_filter",
    "fixed_lag_initial",
    "PairedDifference",
    "PredictiveCheck",
    "paired_difference",
    "paired_brier",
    "holm",
    "predictive_check",
    "stream_seed",
    "__version__",
]
