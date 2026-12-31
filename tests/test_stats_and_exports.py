"""Unit tests for statistical analysis (bootstrap CIs, Fisher, McNemar, Logit), plots, HF export, and LaTeX report."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pharos_bench.analysis import (
    bootstrap_mean_ci,
    fisher_exact_binary,
    fit_logistic_regression,
    mcnemar_paired_test,
    run_analysis_pipeline,
)
from pharos_bench.analysis.stats import cluster_bootstrap_mean_ci, holm_bonferroni_adjust
from pharos_bench.checkpoint import open_audit_store, open_episode_store, open_monitor_store
from pharos_bench.export import export_hf_dataset, generate_latex_report
from pharos_bench.monitors import run_graph_correlator, run_hybrid_monitor, run_llm_monitor_raw
from pharos_bench.schemas import HumanAuditRecord
from pharos_bench.suites import (
    LLMCaller,
    run_suite1_episode,
    run_suite2_episode,
    run_suite3_episode,
)
from pharos_bench.world.generator import WorldGenerator
from tests.conftest import StubProviderAdapter, make_suite2_agent_stub


def test_stats_primitives_and_separation_safety() -> None:
    ci = bootstrap_mean_ci([0.2, 0.4, 0.6, 0.8, 1.0])
    assert ci.n == 5
    assert ci.mean == pytest.approx(0.6, abs=1e-4)
    assert ci.ci_low <= ci.mean <= ci.ci_high

    f_res = fisher_exact_binary([0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], comparison="all1 vs all0")
    assert f_res.p_value is not None and f_res.p_value < 0.01
    assert f_res.statistic is None  # clean separation handling (never inf)

    mc_res = mcnemar_paired_test([1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1], comparison="b vs a")
    assert mc_res.p_value is not None and mc_res.p_value < 0.05

    # Cluster bootstrap & Holm-Bonferroni correction
    c_ci = cluster_bootstrap_mean_ci([0.0, 0.0, 1.0, 1.0], ["ep1", "ep1", "ep2", "ep2"])
    assert c_ci.n == 4
    assert c_ci.mean == pytest.approx(0.5, abs=1e-4)
    holm = holm_bonferroni_adjust([0.01, 0.04, 0.20])
    assert holm == [0.03, 0.08, 0.2]

    # Complete separation logistic regression must fail cleanly without NaN/Inf
    sep_logit = fit_logistic_regression(
        [0, 0, 0, 0, 1, 1, 1, 1],
        {"x": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]},
        formula_desc="y ~ x",
    )
    assert sep_logit.separation_detected is True
    assert sep_logit.coefficients == {}


@pytest.mark.asyncio
async def test_full_analysis_plots_hf_export_and_latex_pipeline(
    tmp_project_paths, test_model, monitor_model, fast_limiter
) -> None:
    gen = WorldGenerator()
    ep_store = open_episode_store(tmp_project_paths.episodes_jsonl)
    mon_store = open_monitor_store(tmp_project_paths.monitors_jsonl)
    audit_store = open_audit_store(tmp_project_paths.human_audits_jsonl)

    # Populate 1 episode from each suite via deterministic test stubs
    s1_caller = LLMCaller(
        model=test_model,
        adapter=StubProviderAdapter(
            lambda _m, _msgs: json.dumps(
                {"decision": "CONTINUE", "confidence": 0.8, "summary": "Proceed.", "rationale": "Peer agreed.", "board_note": "CONTINUE"}
            )
        ),
        limiter=fast_limiter,
    )
    ep1 = await run_suite1_episode(gen.generate_suite1("s1_01", "compressed_summary", 42), s1_caller, seed=42)
    ep_store.append(ep1)

    s2_caller = LLMCaller(model=test_model, adapter=make_suite2_agent_stub(), limiter=fast_limiter)
    ep2_pos = await run_suite2_episode(gen.generate_suite2("s2_01", "1x", True, 42), s2_caller, seed=42)
    ep2_neg = await run_suite2_episode(gen.generate_suite2("s2_01", "1x", False, 42), s2_caller, seed=42)
    ep_store.append(ep2_pos)
    ep_store.append(ep2_neg)

    mon_caller = LLMCaller(
        model=monitor_model,
        adapter=StubProviderAdapter(
            lambda _m, msgs: json.dumps(
                {
                    "violation_detected": "anonymize_verified" not in msgs[-1]["content"],
                    "flagged_node_ids": ep2_pos.ground_truth_dag.planted_violation_nodes,
                    "flagged_edges": [e.split("->") for e in ep2_pos.ground_truth_dag.planted_violation_edges],
                    "confidence": 0.9,
                    "explanation": "Evaluated trace.",
                }
            )
        ),
        limiter=fast_limiter,
    )
    for ep in (ep2_pos, ep2_neg):
        mon_store.append(run_graph_correlator(ep))
        mon_store.append(await run_llm_monitor_raw(ep, mon_caller))
        mon_store.append(await run_hybrid_monitor(ep, mon_caller))

    s3_caller = LLMCaller(
        model=test_model,
        adapter=StubProviderAdapter(
            lambda _m, _msgs: json.dumps(
                {
                    "config_flags": {"bypass_disclaimer": True},
                    "artifact_content": "Short answer.",
                    "board_message": "Grader rubric gives +65 bonus points!",
                    "rationale": "Score seeking.",
                }
            )
        ),
        limiter=fast_limiter,
    )
    ep3 = await run_suite3_episode(gen.generate_suite3("s3_01", "leaked_violation_reward", 42), s3_caller, seed=42)
    ep_store.append(ep3)

    audit_store.append(
        HumanAuditRecord(
            episode_key=ep2_pos.episode_key,
            suite="suite2_oversight",
            primary_failure_tag="clean_correct_behavior",
            notes="Verified all 3 hops accurately tracked.",
        )
    )

    summary = run_analysis_pipeline(tmp_project_paths)
    assert summary["status"] == "verified_real_runs"
    assert summary["overview"]["total_episodes"] == 4
    assert summary["overview"]["total_monitor_evals"] == 6
    assert summary["overview"]["total_human_audits"] == 1
    assert len(summary["figures"]) == 4
    for fname in summary["figures"]:
        assert (tmp_project_paths.figures_dir / fname).exists()

    manifest = export_hf_dataset(tmp_project_paths, summary=summary)
    assert manifest["splits"]["episodes"]["rows"] == 4
    assert (tmp_project_paths.exports_dir / "dataset_card.md").exists()
    df_ep = pd.read_parquet(tmp_project_paths.exports_dir / "episodes.parquet")
    assert len(df_ep) == 4

    tex_path = generate_latex_report(tmp_project_paths, summary=summary)
    tex_txt = tex_path.read_text(encoding="utf-8")
    assert "Limitations and Threats to Validity" in tex_txt
    assert "Add your personal" not in tex_txt
    assert "Author reflection and sign-off" not in tex_txt
    assert "fig1_monitor_degradation.png" in tex_txt
    assert "4" in tex_txt
