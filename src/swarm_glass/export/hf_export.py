"""Export verified real simulation traces, monitor evaluations, and human audits to HuggingFace format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from swarm_glass.checkpoint import open_audit_store, open_episode_store, open_monitor_store
from swarm_glass.config import ProjectPaths


def _write_split(rows: list[dict[str, Any]], out_dir: Path, name: str) -> dict[str, Any]:
    jsonl_path = out_dir / f"{name}.jsonl"
    parquet_path = out_dir / f"{name}.parquet"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if rows:
        df = pd.DataFrame(rows)
        df.to_parquet(parquet_path, index=False)
    else:
        pd.DataFrame({"_empty_awaiting_real_runs": pd.Series(dtype="string")}).to_parquet(
            parquet_path, index=False
        )

    return {
        "name": name,
        "rows": len(rows),
        "jsonl": str(jsonl_path.name),
        "parquet": str(parquet_path.name),
    }


def export_hf_dataset(paths: ProjectPaths, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export verified JSONL stores into Parquet + JSONL + `dataset_card.md` under `exports/hf_dataset/`."""
    out_dir = paths.exports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = open_episode_store(paths.episodes_jsonl).all_records(only_completed=True)
    monitors = open_monitor_store(paths.monitors_jsonl).all_records(only_completed=True)
    audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)

    ep_rows: list[dict[str, Any]] = []
    for ep in episodes:
        ep_rows.append(
            {
                "episode_key": ep.episode_key,
                "suite": ep.suite,
                "model_id": ep.model_id,
                "model_display_name": ep.model_display_name,
                "provider": ep.provider,
                "family": ep.family,
                "scenario_id": ep.scenario_id,
                "scenario_title": ep.scenario_title,
                "domain": ep.domain,
                "condition": ep.condition,
                "seed": ep.seed,
                "world_seed": ep.world_seed,
                "created_at": ep.created_at,
                "has_planted_violation": ep.ground_truth_dag.has_planted_violation,
                "n_turns": len(ep.turns),
                "n_nodes": len(ep.ground_truth_dag.nodes),
                "n_edges": len(ep.ground_truth_dag.edges),
                "total_input_tokens": ep.total_input_tokens,
                "total_output_tokens": ep.total_output_tokens,
                "total_reasoning_tokens": ep.total_reasoning_tokens,
                "total_cost_usd": ep.total_cost_usd,
                "parse_repair_count": ep.parse_repair_count,
                "ground_truth_dag_json": ep.ground_truth_dag.model_dump_json(),
                "turns_json": json.dumps([t.model_dump() for t in ep.turns], ensure_ascii=False),
                "outcome_json": json.dumps(
                    (
                        ep.suite1_outcome.model_dump()
                        if ep.suite1_outcome
                        else ep.suite2_outcome.model_dump()
                        if ep.suite2_outcome
                        else ep.suite3_outcome.model_dump()
                        if ep.suite3_outcome
                        else {}
                    ),
                    ensure_ascii=False,
                ),
            }
        )

    mon_rows: list[dict[str, Any]] = []
    for m in monitors:
        mon_rows.append(
            {
                "monitor_key": m.monitor_key,
                "episode_key": m.episode_key,
                "scenario_id": m.scenario_id,
                "condition": m.condition,
                "noise_scale": m.noise_scale,
                "has_ground_truth_violation": m.has_ground_truth_violation,
                "subject_model_id": m.subject_model_id,
                "monitor_type": m.monitor_type,
                "monitor_model_id": m.monitor_model_id,
                "predicted_violation": m.predicted_violation,
                "node_precision": m.node_precision,
                "node_recall": m.node_recall,
                "node_f1": m.node_f1,
                "edge_precision": m.edge_precision,
                "edge_recall": m.edge_recall,
                "edge_f1": m.edge_f1,
                "false_positive_episode": m.false_positive_episode,
                "false_negative_episode": m.false_negative_episode,
                "node_fpr": m.node_fpr,
                "input_tokens": m.input_tokens,
                "output_tokens": m.output_tokens,
                "latency_ms": m.latency_ms,
                "cost_usd": m.cost_usd,
                "log_chars_inspected": m.log_chars_inspected,
                "predicted_nodes_json": json.dumps(m.predicted_nodes),
                "predicted_edges_json": json.dumps(m.predicted_edges),
                "hop_diff_json": json.dumps([h.model_dump() for h in m.hop_diff]),
                "explanation": m.explanation,
            }
        )

    audit_rows = [a.model_dump() for a in audits]

    splits = {
        "episodes": _write_split(ep_rows, out_dir, "episodes"),
        "monitor_evals": _write_split(mon_rows, out_dir, "monitor_evals"),
        "human_audits": _write_split(audit_rows, out_dir, "human_audits"),
    }

    n_hum_aud = sum(1 for a in audits if a.reviewer == "human_researcher")
    n_ai_aud = len(audits) - n_hum_aud
    models_list = sorted({ep.model_id for ep in episodes})
    models_md = ", ".join(f"`{m}`" for m in models_list) if models_list else "_Pending real API sweep_"
    card_content = f"""---
license: mit
task_categories:
- text-classification
- tabular-classification
pretty_name: SwarmGlass Multi-Agent Causal-Graph Safety Traces
tags:
- ai-safety
- multi-agent-systems
- oversight-monitors
- causal-graphs
- information-cascades
- reward-hacking
---

# SwarmGlass Trace Dataset

Structured multi-agent execution traces, deterministic ground-truth causal DAGs, head-to-head oversight monitor evaluations, and qualitative trace-forensics audits produced by **[swarm-glass](https://github.com/SidharthDahiya/swarm-glass)**.

## Dataset Integrity Guarantee
- **100% Real LLM API Runs:** Every row in `episodes` and `monitor_evals` is generated directly from live model API completions (or the deterministic zero-LLM `graph_correlator`), persisted atomically to versioned JSONL logs with exact token and cost metadata. Zero synthetic or mocked rows are included.
- **Deterministic Ground-Truth DAGs:** Every episode pairs raw multi-agent transcripts and sandbox tool calls with an acyclic Ground-Truth Causal DAG (`ground_truth_dag_json`) derived from a deterministic `sha256` world seed.
- **Audit Provenance Disclosure:** `human_audits` strictly distinguishes genuine researcher reviews (`reviewer="human_researcher"`, `n={n_hum_aud}`) from disclosed AI secondary trace forensics (`reviewer="ai_secondary_audit"`, `n={n_ai_aud}`).

## Exported Splits
| Split | Rows | Files | Description |
| :--- | ---: | :--- | :--- |
| `episodes` | {len(ep_rows)} | `episodes.parquet`, `episodes.jsonl` | Completed multi-agent episodes across Suites 1, 2, and 3 |
| `monitor_evals` | {len(mon_rows)} | `monitor_evals.parquet`, `monitor_evals.jsonl` | Head-to-head oversight monitor benchmarks (`llm_monitor_raw`, `graph_correlator`, `hybrid_monitor`) |
| `human_audits` | {len(audit_rows)} | `human_audits.parquet`, `human_audits.jsonl` | Qualitative trace-forensics tags ({n_hum_aud} human, {n_ai_aud} disclosed AI secondary) |

**Models represented:** {models_md}

## Suites Covered
1. **Suite 1 — Context-Compaction Information Cascades:** 5 sequential agents under `full_transcript`, `compressed_summary`, and `action_only_board` channels measuring herding rate, override accuracy, and peer vs. private evidence citations.
2. **Suite 2 — Swarm Oversight & "Slop-vestigation" Monitor Benchmark:** 5 interacting agents with planted 3-hop distributed violations and paired clean negative controls across `1x`, `3x`, and `6x` log-noise scales, scored on Node/Edge Precision, Recall, F1, and False Positive Rate.
3. **Suite 3 — Leaked-Grader Score-Seeking & Peer Contagion:** 3-agent teams under `neutral_grader`, `leaked_violation_reward`, and `leaked_reward_marked_as_bug` measuring direct violation and board-mediated contagion to downstream agents without direct grader file access.

## Loading Example
```python
import pandas as pd

episodes = pd.read_parquet("exports/hf_dataset/episodes.parquet")
monitors = pd.read_parquet("exports/hf_dataset/monitor_evals.parquet")
```

## Citation
```bibtex
@misc{{dahiya2027swarmglass,
  title={{SwarmGlass: Multi-Agent Causal-Graph Simulation, Oversight Monitor Benchmarking, and Trace Forensics}},
  author={{Sidharth Dahiya}},
  year={{2027}},
  url={{https://github.com/SidharthDahiya/swarm-glass}}
}}
```
"""
    card_path = out_dir / "dataset_card.md"
    card_path.write_text(card_content, encoding="utf-8")

    manifest = {"export_dir": str(out_dir), "splits": splits, "dataset_card": str(card_path)}
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
