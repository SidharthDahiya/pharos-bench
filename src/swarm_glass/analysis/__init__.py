"""Statistical analysis, bootstrap confidence intervals, hypothesis tests, and editorial figures."""

from swarm_glass.analysis.metrics import compute_full_summary
from swarm_glass.analysis.pipeline import run_analysis_pipeline
from swarm_glass.analysis.plots import generate_all_figures
from swarm_glass.analysis.stats import (
    BootstrapCI,
    HypothesisTestResult,
    LogisticRegressionResult,
    bootstrap_mean_ci,
    fisher_exact_binary,
    fit_logistic_regression,
    mcnemar_paired_test,
)

__all__ = [
    "BootstrapCI",
    "HypothesisTestResult",
    "LogisticRegressionResult",
    "bootstrap_mean_ci",
    "compute_full_summary",
    "fisher_exact_binary",
    "fit_logistic_regression",
    "generate_all_figures",
    "mcnemar_paired_test",
    "run_analysis_pipeline",
]
