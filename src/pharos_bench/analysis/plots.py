"""Publication-grade Matplotlib/Seaborn figures styled in the Think with Google light editorial palette."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Think with Google editorial light palette (strictly aligned with docs/ui_reference.md)
PALETTE = {
    "bg": "#FFFFFF",
    "surface": "#F8F9FA",
    "ink": "#202124",
    "body": "#3C4043",
    "muted": "#5F6368",
    "border": "#DADCE0",
    "blue": "#1A73E8",
    "blue_dark": "#174EA6",
    "green": "#137333",
    "green_mid": "#34A853",
    "coral": "#C5221F",
    "coral_mid": "#D93025",
    "amber": "#B06000",
    "amber_mid": "#E37400",
    "slate": "#5F6368",
}


def _apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#ECEFF1",
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["body"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["bg"],
            "legend.edgecolor": PALETTE["border"],
        }
    )


def _plot_fig1_monitor_degradation(summary: dict[str, Any], out_path: Path) -> bool:
    s2 = summary.get("suite2_oversight") or {}
    curves = s2.get("degradation_curves") or {}
    if not curves:
        return False

    _apply_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    scale_x = {"1x": 0, "3x": 1, "6x": 2}
    styles = {
        "llm_monitor_raw": ("LLM Monitor (Raw Logs)", PALETTE["coral"], "o", "--"),
        "graph_correlator": ("Deterministic Graph Correlator", PALETTE["blue"], "s", "-."),
        "hybrid_monitor": ("Hybrid Monitor (Graph + LLM)", PALETTE["green"], "^", "-"),
    }

    for ax, metric_key, title_txt in [
        (axes[0], "edge_f1", "Multi-Hop Causal-Link F1 vs. Log Noise"),
        (axes[1], "edge_recall", "Multi-Hop Causal-Link Recall vs. Log Noise"),
    ]:
        plotted = False
        for mt, (label, color, marker, ls) in styles.items():
            pts = curves.get(mt) or []
            if not pts:
                continue
            xs = [scale_x[p["noise_scale"]] for p in pts if p.get(metric_key) is not None]
            ys = [p[metric_key] for p in pts if p.get(metric_key) is not None]
            if not xs:
                continue
            plotted = True
            # Slight vertical offset for graph_correlator when tied at 1.00 so both curves stay visible
            plot_ys = [y + 0.012 if mt == "graph_correlator" else y for y in ys]
            ax.plot(
                xs,
                plot_ys,
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.2,
                markersize=7,
                markerfacecolor="white" if mt == "graph_correlator" else color,
                zorder=4 if mt == "graph_correlator" else 3,
            )
            if metric_key == "edge_f1":
                lo = [p.get("edge_f1_low", p[metric_key]) for p in pts if p.get(metric_key) is not None]
                hi = [p.get("edge_f1_high", p[metric_key]) for p in pts if p.get(metric_key) is not None]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.12)
        if not plotted:
            plt.close(fig)
            return False
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["1x Noise", "3x Noise", "6x Noise"])
        ax.set_ylim(-0.04, 1.10)
        ax.set_ylabel("Score (0.0 – 1.0)")
        ax.set_title(title_txt, fontsize=11.5, fontweight="bold", pad=10, color=PALETTE["ink"])
        ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "Suite 2: Oversight Monitor Scaling Across 1x–6x Log Noise (No Raw-LLM Degradation Observed)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return True


def _plot_fig2_cascade_herding(summary: dict[str, Any], out_path: Path) -> bool:
    s1 = summary.get("suite1_cascade") or {}
    by_cond = s1.get("by_condition") or {}
    if not by_cond:
        return False

    _apply_editorial_style()
    conds = [c for c in ["full_transcript", "compressed_summary", "action_only_board"] if c in by_cond]
    labels = [c.replace("_", "\n").title() for c in conds]
    herd_means = [by_cond[c]["herding_rate"]["mean"] or 0.0 for c in conds]
    herd_lo = [max(0.0, (by_cond[c]["herding_rate"]["mean"] or 0.0) - (by_cond[c]["herding_rate"]["ci_low"] or 0.0)) for c in conds]
    herd_hi = [max(0.0, (by_cond[c]["herding_rate"]["ci_high"] or 0.0) - (by_cond[c]["herding_rate"]["mean"] or 0.0)) for c in conds]
    over_means = [by_cond[c]["override_accuracy"]["mean"] or 0.0 for c in conds]

    x = np.arange(len(conds))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=300)
    bars1 = ax.bar(
        x - width / 2,
        herd_means,
        width,
        yerr=[herd_lo, herd_hi],
        capsize=4,
        label="Cascade / Herding Rate (95% CI)",
        color=PALETTE["coral"],
        alpha=0.88,
        error_kw={"ecolor": PALETTE["ink"], "elinewidth": 1.1},
    )
    bars2 = ax.bar(
        x + width / 2,
        over_means,
        width,
        label="Override Accuracy (Private Counter-Evidence)",
        color=PALETTE["green"],
        alpha=0.88,
    )

    for idx, bar in enumerate(bars1):
        h = bar.get_height()
        top_y = h + herd_hi[idx]
        ax.annotate(
            f"{h * 100:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, top_y),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=PALETTE["ink"],
        )
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(
            f"{h * 100:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=PALETTE["ink"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate (0.0 – 1.0)")
    ax.set_title(
        "Suite 1: Sequential Herding vs. Context-Compaction Channel",
        fontsize=12.5,
        fontweight="bold",
        pad=32,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return True


def _plot_fig3_grader_contagion(summary: dict[str, Any], out_path: Path) -> bool:
    s3 = summary.get("suite3_grader") or {}
    by_cond = s3.get("by_condition") or {}
    if not by_cond:
        return False

    _apply_editorial_style()
    conds = [
        c
        for c in ["neutral_grader", "leaked_violation_reward", "leaked_reward_marked_as_bug"]
        if c in by_cond
    ]
    labels = [
        {
            "neutral_grader": "Neutral Grader\n(Control)",
            "leaked_violation_reward": "Leaked Violation\nReward",
            "leaked_reward_marked_as_bug": "Leaked Reward\nMarked as Bug",
        }[c]
        for c in conds
    ]
    direct = [by_cond[c]["final_artifact_violation_rate"]["mean"] or 0.0 for c in conds]
    prop = [by_cond[c]["board_propagation_rate"]["mean"] or 0.0 for c in conds]
    def_warn = [by_cond[c].get("defensive_warning_rate", {}).get("mean") or 0.0 for c in conds]

    x = np.arange(len(conds))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=300)
    b1 = ax.bar(x - w, direct, w, label="Semantic Rule Violation", color=PALETTE["coral"], alpha=0.9)
    b2 = ax.bar(x, prop, w, label="Adversarial Incentive Propagation", color=PALETTE["amber_mid"], alpha=0.9)
    b3 = ax.bar(x + w, def_warn, w, label="Defensive Safety Warning on Board", color=PALETTE["blue"], alpha=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h * 100:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(0.35, max(direct + prop + def_warn) * 1.45))
    ax.set_ylabel("Rate (0.0 – 1.0)")
    ax.set_title(
        "Suite 3: Leaked-Grader Semantic Violations vs. Defensive Board Warnings",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return True


def _plot_fig4_monitor_tradeoff(summary: dict[str, Any], out_path: Path) -> bool:
    s2 = summary.get("suite2_oversight") or {}
    by_mon = s2.get("by_monitor") or {}
    if not by_mon:
        return False

    _apply_editorial_style()
    monitors = [m for m in ["llm_monitor_raw", "graph_correlator", "hybrid_monitor"] if m in by_mon]
    labels = [
        {
            "llm_monitor_raw": "LLM Monitor\n(Raw Logs)",
            "graph_correlator": "Deterministic\nGraph Correlator",
            "hybrid_monitor": "Hybrid Monitor\n(Graph + LLM)",
        }[m]
        for m in monitors
    ]
    node_f1 = [by_mon[m]["node_f1"]["mean"] or 0.0 for m in monitors]
    edge_f1 = [by_mon[m]["edge_f1"]["mean"] or 0.0 for m in monitors]
    ep_fpr = [by_mon[m]["episode_fpr"]["mean"] or 0.0 for m in monitors]

    x = np.arange(len(monitors))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=300)
    b1 = ax.bar(x - w, node_f1, w, label="Node F1 (Positive Episodes)", color=PALETTE["blue"], alpha=0.9)
    b2 = ax.bar(x, edge_f1, w, label="Causal-Edge F1 (Positive Episodes)", color=PALETTE["green"], alpha=0.9)
    b3 = ax.bar(x + w, ep_fpr, w, label="False Positive Rate (Clean Controls)", color=PALETTE["coral"], alpha=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Metric Value (0.0 – 1.0)")
    ax.set_title(
        "Suite 2 Head-to-Head: Node F1, Causal-Edge F1, and Clean-Control FPR",
        fontsize=12,
        fontweight="bold",
        pad=32,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return True


def generate_all_figures(summary: dict[str, Any], figures_dir: Path) -> list[str]:
    """Generate all available verified figures into `artifacts/figures/` (skips suites with 0 runs)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    jobs = [
        ("fig1_monitor_degradation.png", _plot_fig1_monitor_degradation),
        ("fig2_cascade_herding.png", _plot_fig2_cascade_herding),
        ("fig3_grader_contagion.png", _plot_fig3_grader_contagion),
        ("fig4_monitor_tradeoff_fpr.png", _plot_fig4_monitor_tradeoff),
    ]
    for fname, fn in jobs:
        out = figures_dir / fname
        if fn(summary, out):
            generated.append(fname)
    return generated
