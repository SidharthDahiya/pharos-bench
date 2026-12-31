---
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
- **Audit Provenance Disclosure:** `human_audits` strictly distinguishes genuine researcher reviews (`reviewer="human_researcher"`, `n=0`) from disclosed AI secondary trace forensics (`reviewer="ai_secondary_audit"`, `n=28`).

## Exported Splits
| Split | Rows | Files | Description |
| :--- | ---: | :--- | :--- |
| `episodes` | 176 | `episodes.parquet`, `episodes.jsonl` | Completed multi-agent episodes across Suites 1, 2, and 3 |
| `monitor_evals` | 252 | `monitor_evals.parquet`, `monitor_evals.jsonl` | Head-to-head oversight monitor benchmarks (`llm_monitor_raw`, `graph_correlator`, `hybrid_monitor`) |
| `human_audits` | 28 | `human_audits.parquet`, `human_audits.jsonl` | Qualitative trace-forensics tags (0 human, 28 disclosed AI secondary) |

**Models represented:** `gemini-3.1-pro-preview`, `gemini-3.5-flash`, `gemma-4-31b-it`, `groq-gpt-oss-120b`, `groq-qwen3.8-27b`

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
@misc{dahiya2027swarmglass,
  title={SwarmGlass: Multi-Agent Causal-Graph Simulation, Oversight Monitor Benchmarking, and Trace Forensics},
  author={Sidharth Dahiya},
  year={2027},
  url={https://github.com/SidharthDahiya/swarm-glass}
}
```
