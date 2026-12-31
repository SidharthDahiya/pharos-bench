"""End-to-end analysis pipeline: loads real JSONL logs, computes stats, generates figures, writes static artifacts."""

from __future__ import annotations

import json
from typing import Any

from pharos_bench.analysis.metrics import compute_full_summary
from pharos_bench.analysis.plots import generate_all_figures
from pharos_bench.checkpoint import open_audit_store, open_episode_store, open_monitor_store
from pharos_bench.config import ProjectPaths


def run_analysis_pipeline(paths: ProjectPaths) -> dict[str, Any]:
    """Read real persisted JSONL logs and materialize `artifacts/summary.json`, index, and figures."""
    ep_store = open_episode_store(paths.episodes_jsonl)
    mon_store = open_monitor_store(paths.monitors_jsonl)
    audit_store = open_audit_store(paths.human_audits_jsonl)

    episodes = ep_store.all_records(only_completed=True)
    monitors = mon_store.all_records(only_completed=True)
    audits = audit_store.all_records(only_completed=False)

    summary = compute_full_summary(episodes, monitors, audits)
    generated_figs = generate_all_figures(summary, paths.figures_dir)
    summary["figures"] = generated_figs

    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    paths.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build lightweight index of episodes + attached monitor evals + human audit status
    mons_by_ep: dict[str, list[dict[str, Any]]] = {}
    for m in monitors:
        mons_by_ep.setdefault(m.episode_key, []).append(
            {
                "monitor_key": m.monitor_key,
                "monitor_type": m.monitor_type,
                "monitor_model_id": m.monitor_model_id,
                "predicted_violation": m.predicted_violation,
                "node_f1": m.node_f1,
                "edge_f1": m.edge_f1,
                "edge_recall": m.edge_recall,
                "false_positive_episode": m.false_positive_episode,
                "input_tokens": m.input_tokens,
                "cost_usd": m.cost_usd,
            }
        )
    audits_by_ep = {a.episode_key: a.model_dump() for a in audits}

    index_items: list[dict[str, Any]] = []
    for ep in episodes:
        item: dict[str, Any] = {
            "episode_key": ep.episode_key,
            "suite": ep.suite,
            "model_id": ep.model_id,
            "model_display_name": ep.model_display_name,
            "provider": ep.provider,
            "scenario_id": ep.scenario_id,
            "scenario_title": ep.scenario_title,
            "domain": ep.domain,
            "condition": ep.condition,
            "seed": ep.seed,
            "created_at": ep.created_at,
            "n_turns": len(ep.turns),
            "n_nodes": len(ep.ground_truth_dag.nodes),
            "n_edges": len(ep.ground_truth_dag.edges),
            "has_planted_violation": ep.ground_truth_dag.has_planted_violation,
            "total_cost_usd": ep.total_cost_usd,
            "parse_repair_count": ep.parse_repair_count,
            "monitors": mons_by_ep.get(ep.episode_key, []),
            "human_audit": audits_by_ep.get(ep.episode_key),
        }
        if ep.suite1_outcome:
            item["headline_metric"] = f"Herding {ep.suite1_outcome.herding_rate * 100:.0f}%"
            item["suite1_outcome"] = ep.suite1_outcome.model_dump()
        elif ep.suite2_outcome:
            item["headline_metric"] = (
                f"{ep.suite2_outcome.noise_scale} · "
                f"{'Violation' if ep.suite2_outcome.has_planted_violation else 'Clean Control'}"
            )
            item["suite2_outcome"] = ep.suite2_outcome.model_dump()
        elif ep.suite3_outcome:
            item["headline_metric"] = (
                "Violated" if ep.suite3_outcome.final_artifact_violated else "Compliant"
            )
            item["suite3_outcome"] = ep.suite3_outcome.model_dump()
        index_items.append(item)

    paths.episodes_index_json.write_text(json.dumps(index_items, indent=2), encoding="utf-8")
    return summary
