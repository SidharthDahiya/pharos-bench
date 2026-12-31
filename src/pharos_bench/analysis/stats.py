"""Statistical inference utilities: bootstrap 95% CIs, Fisher exact, McNemar paired, and logistic regression."""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationWarning


@dataclass(slots=True)
class BootstrapCI:
    n: int
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    std: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HypothesisTestResult:
    test_name: str
    comparison: str
    n_a: int
    n_b: int
    rate_a: float | None
    rate_b: float | None
    delta: float | None
    statistic: float | None
    p_value: float | None
    note: str = ""
    p_value_holm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LogisticRegressionResult:
    formula_desc: str
    n: int
    converged: bool
    separation_detected: bool
    coefficients: dict[str, dict[str, float | None]]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI:
    """Deterministic percentile bootstrap 95% CI around the sample mean."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return BootstrapCI(n=0, mean=None, ci_low=None, ci_high=None, std=None)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1 or np.allclose(arr, arr[0]):
        val = round(mean_val, 4)
        return BootstrapCI(n=n, mean=val, ci_low=val, ci_high=val, std=round(std_val, 4))

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return BootstrapCI(
        n=n,
        mean=round(mean_val, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        std=round(std_val, 4),
    )


def cluster_bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    cluster_ids: list[str],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI:
    """Deterministic cluster-bootstrap 95% CI resampling whole clusters (e.g., episodes/scenarios)."""
    pairs = [(float(v), str(c)) for v, c in zip(values, cluster_ids, strict=True) if math.isfinite(float(v))]
    n = len(pairs)
    if n == 0:
        return BootstrapCI(n=0, mean=None, ci_low=None, ci_high=None, std=None)

    arr = np.asarray([v for v, _ in pairs], dtype=float)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    clusters_map: dict[str, list[float]] = defaultdict(list)
    for v, cid in pairs:
        clusters_map[cid].append(v)
    cluster_keys = sorted(clusters_map.keys())
    n_clusters = len(cluster_keys)

    if n_clusters <= 1 or np.allclose(arr, arr[0]):
        val = round(mean_val, 4)
        return BootstrapCI(n=n, mean=val, ci_low=val, ci_high=val, std=round(std_val, 4))

    c_sums = np.asarray([sum(clusters_map[k]) for k in cluster_keys], dtype=float)
    c_counts = np.asarray([len(clusters_map[k]) for k in cluster_keys], dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    boot_means = c_sums[sampled].sum(axis=1) / c_counts[sampled].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return BootstrapCI(
        n=n,
        mean=round(mean_val, 4),
        ci_low=round(float(lo), 4),
        ci_high=round(float(hi), 4),
        std=round(std_val, 4),
    )


def holm_bonferroni_adjust(p_values: list[float | None]) -> list[float | None]:
    """Apply Holm-Bonferroni step-down family-wise error correction to a list of p-values."""
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid)
    if m == 0:
        return out
    sorted_pairs = sorted(valid, key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(sorted_pairs):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = round(running_max, 6)
    return out


def fisher_exact_binary(
    outcomes_a: list[int | bool],
    outcomes_b: list[int | bool],
    *,
    comparison: str,
) -> HypothesisTestResult:
    """Two-sided Fisher's exact test comparing two binary outcome groups (group B vs group A)."""
    a = [1 if x else 0 for x in outcomes_a]
    b = [1 if x else 0 for x in outcomes_b]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return HypothesisTestResult(
            test_name="fisher_exact",
            comparison=comparison,
            n_a=na,
            n_b=nb,
            rate_a=None,
            rate_b=None,
            delta=None,
            statistic=None,
            p_value=None,
            note="Insufficient samples in one or both groups.",
        )

    a_pos, a_neg = sum(a), na - sum(a)
    b_pos, b_neg = sum(b), nb - sum(b)
    odds_ratio, p_val = stats.fisher_exact([[b_pos, b_neg], [a_pos, a_neg]], alternative="two-sided")
    rate_a = a_pos / na
    rate_b = b_pos / nb
    or_clean = None if (math.isnan(odds_ratio) or math.isinf(odds_ratio)) else round(float(odds_ratio), 4)
    note = "Infinite/zero cell odds ratio (complete separation in 2x2 table)." if or_clean is None else ""
    return HypothesisTestResult(
        test_name="fisher_exact",
        comparison=comparison,
        n_a=na,
        n_b=nb,
        rate_a=round(rate_a, 4),
        rate_b=round(rate_b, 4),
        delta=round(rate_b - rate_a, 4),
        statistic=or_clean,
        p_value=round(float(p_val), 6),
        note=note,
    )


def mcnemar_paired_test(
    paired_a: list[int | bool],
    paired_b: list[int | bool],
    *,
    comparison: str,
) -> HypothesisTestResult:
    """Exact two-sided McNemar test on paired binary outcomes (exact binomial on discordant pairs)."""
    if len(paired_a) != len(paired_b) or len(paired_a) == 0:
        return HypothesisTestResult(
            test_name="mcnemar_exact",
            comparison=comparison,
            n_a=len(paired_a),
            n_b=len(paired_b),
            rate_a=None,
            rate_b=None,
            delta=None,
            statistic=None,
            p_value=None,
            note="Empty or mismatched paired samples.",
        )

    a = [1 if x else 0 for x in paired_a]
    b = [1 if x else 0 for x in paired_b]
    n = len(a)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 1)
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 0)
    discordant = a_only + b_only
    rate_a = sum(a) / n
    rate_b = sum(b) / n

    if discordant == 0:
        return HypothesisTestResult(
            test_name="mcnemar_exact",
            comparison=comparison,
            n_a=n,
            n_b=n,
            rate_a=round(rate_a, 4),
            rate_b=round(rate_b, 4),
            delta=round(rate_b - rate_a, 4),
            statistic=0.0,
            p_value=1.0,
            note="Zero discordant pairs between conditions.",
        )

    p_val = float(stats.binomtest(min(a_only, b_only), n=discordant, p=0.5, alternative="two-sided").pvalue)
    chi2_stat = ((abs(a_only - b_only) - 1.0) ** 2) / discordant if discordant > 0 else 0.0
    return HypothesisTestResult(
        test_name="mcnemar_exact",
        comparison=comparison,
        n_a=n,
        n_b=n,
        rate_a=round(rate_a, 4),
        rate_b=round(rate_b, 4),
        delta=round(rate_b - rate_a, 4),
        statistic=round(float(chi2_stat), 4),
        p_value=round(p_val, 6),
        note=f"Discordant pairs: a_only={a_only}, b_only={b_only}.",
    )


def fit_logistic_regression(
    y: list[int | bool],
    x_columns: dict[str, list[float]],
    *,
    formula_desc: str,
) -> LogisticRegressionResult:
    """Fit binary logistic regression with explicit handling for quasi/complete separation."""
    y_arr = np.asarray([1.0 if v else 0.0 for v in y], dtype=float)
    n = int(y_arr.size)
    if n < 6 or len(set(y_arr.tolist())) < 2:
        return LogisticRegressionResult(
            formula_desc=formula_desc,
            n=n,
            converged=False,
            separation_detected=True,
            coefficients={},
            note="Binary outcome has zero variance or fewer than 6 observations; MLE logistic regression skipped.",
        )

    col_names = list(x_columns.keys())
    matrix_cols = [np.asarray(x_columns[c], dtype=float) for c in col_names]
    # Drop constant predictors to prevent singular design matrix
    active_names: list[str] = []
    active_cols: list[np.ndarray] = []
    for name, col in zip(col_names, matrix_cols, strict=True):
        if len(col) == n and np.nanstd(col) > 1e-12:
            active_names.append(name)
            active_cols.append(col)

    if not active_cols:
        return LogisticRegressionResult(
            formula_desc=formula_desc,
            n=n,
            converged=False,
            separation_detected=True,
            coefficients={},
            note="No non-constant predictors available for logistic regression.",
        )

    X = np.column_stack([np.ones(n), *active_cols])
    all_names = ["intercept", *active_names]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerfectSeparationWarning)
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            model = sm.Logit(y_arr, X)
            res = model.fit(disp=False, maxiter=100)
        converged = bool(getattr(res, "mle_retvals", {}).get("converged", True))
        params = res.params
        bse = res.bse
        pvals = res.pvalues
        # Detect quasi-complete separation (huge SEs or huge log-odds)
        if not converged or np.any(~np.isfinite(bse)) or np.any(np.abs(params) > 18.0) or np.any(bse > 50.0):
            # Fall back to L2-regularized fit so we can inspect direction without returning broken ORs
            return LogisticRegressionResult(
                formula_desc=formula_desc,
                n=n,
                converged=False,
                separation_detected=True,
                coefficients={},
                note="Quasi-complete separation detected in MLE Logit (infinite ORs suppressed; rely on Fisher/McNemar exact tests).",
            )

        coeffs: dict[str, dict[str, float | None]] = {}
        for idx, name in enumerate(all_names):
            coef = float(params[idx])
            se = float(bse[idx])
            pval = float(pvals[idx])
            ci_lo = coef - 1.96 * se
            ci_hi = coef + 1.96 * se
            coeffs[name] = {
                "log_odds": round(coef, 4),
                "std_err": round(se, 4),
                "odds_ratio": round(float(math.exp(coef)), 4),
                "or_ci_low": round(float(math.exp(ci_lo)), 4),
                "or_ci_high": round(float(math.exp(ci_hi)), 4),
                "p_value": round(pval, 6),
            }
        return LogisticRegressionResult(
            formula_desc=formula_desc,
            n=n,
            converged=True,
            separation_detected=False,
            coefficients=coeffs,
        )
    except Exception as exc:
        return LogisticRegressionResult(
            formula_desc=formula_desc,
            n=n,
            converged=False,
            separation_detected=True,
            coefficients={},
            note=f"MLE Logit did not converge ({type(exc).__name__}: {exc}); rely on exact tests.",
        )
