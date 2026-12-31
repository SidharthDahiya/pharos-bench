"""Statistical analysis, bootstrap confidence intervals, hypothesis tests, and editorial figures."""

from pharos_bench.analysis.metrics import compute_full_summary
from pharos_bench.analysis.pipeline import run_analysis_pipeline
from pharos_bench.analysis.plots import generate_all_figures
from pharos_bench.analysis.stats import (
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
