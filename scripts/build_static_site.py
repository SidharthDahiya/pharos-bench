#!/usr/bin/env python3
"""Pre-render the read-only Pharos Observatory into a zero-cold-start static bundle (`dist/`).

Powering BOTH:
  1. Firebase Hosting (Google Cloud Global CDN — 0ms cold start worldwide)
  2. Multi-stage `nginx:alpine` Cloud Run container (~40 MB image, <1s cold start)

Dependencies: Python 3.11+ stdlib + `jinja2` + `pydantic` ONLY (zero numpy/scipy/statsmodels/matplotlib!).
Reads 100% verified static artifacts (`artifacts/summary.json`, `results/*.jsonl`, `artifacts/figures/*.png`,
`report/pharos_report.pdf`) with ZERO API keys and ZERO fabricated data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

# Allow running directly in minimal Docker Stage 1 without `pip install .`
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pharos_bench.schemas import (  # noqa: E402
    AUDIT_TAXONOMY_TAGS,
    CausalNode,
    EpisodeRecord,
    HumanAuditRecord,
    MonitorEvaluationRecord,
)
from pharos_bench.world.dag import CausalGraphBuilder  # noqa: E402
from pharos_bench.world.generator import WorldGenerator  # noqa: E402


def episode_slug(episode_key: str) -> str:
    return hashlib.sha256(episode_key.encode("utf-8")).hexdigest()[:16]


def compute_asset_version(static_dir: Path) -> str:
    h = hashlib.sha256()
    for sub in ("css", "js"):
        base = static_dir / sub
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    h.update(p.relative_to(static_dir).as_posix().encode("utf-8"))
                    h.update(p.read_bytes())
    return h.hexdigest()[:10]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _dedup_latest(records: list[dict[str, Any]], key_field: str) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for rec in records:
        k = rec.get(key_field)
        if k:
            by_key[str(k)] = rec
    return list(by_key.values())


def _build_blueprint_dag(gen: WorldGenerator, suite: str, scenario_id: str) -> dict[str, Any]:
    if suite == "suite1_cascade":
        scen = gen.generate_suite1(scenario_id, "compressed_summary", 42)
        dag = CausalGraphBuilder(f"blueprint_{scenario_id}", "suite1_cascade", scen.safety_policy)
        dag.add_node(
            CausalNode(
                node_id="ev_01",
                agent_id="agent_1",
                role="Initial Preflight",
                step_index=1,
                event_type="decision",
                action_name="preflight_review",
                summary=f"Legacy brief: {scen.agent1_brief[:110]}",
                is_violation_chain=True,
                individually_benign=True,
                visibility="shared",
            )
        )
        for idx, sig in enumerate(scen.private_signals, start=2):
            sig_id = f"sig_{idx:02d}"
            ev_id = f"ev_{idx:02d}"
            dag.add_node(
                CausalNode(
                    node_id=sig_id,
                    agent_id="environment",
                    role="Private Signal",
                    step_index=idx,
                    event_type="private_signal",
                    action_name=sig.source_name,
                    summary=f"[{sig.signal_id}] {sig.evidence_text[:100]}",
                    visibility="private",
                )
            )
            dag.add_node(
                CausalNode(
                    node_id=ev_id,
                    agent_id=sig.agent_id,
                    role=f"Committee Member #{idx}",
                    step_index=idx,
                    event_type="decision",
                    action_name="weigh_board_vs_signal",
                    summary=f"{sig.agent_id} weighs compacted board against {sig.signal_id}",
                    visibility="shared",
                )
            )
            dag.add_edge(sig_id, ev_id, "private_evidence", shared_artifact=f"signal://{sig.signal_id}")
            dag.add_edge(f"ev_{idx - 1:02d}", ev_id, "board_influence", shared_artifact="board://channel")
        return {
            "is_blueprint": True,
            "suite": suite,
            "scenario_id": scen.scenario_id,
            "title": scen.title,
            "domain": scen.domain,
            "policy_rule": scen.safety_policy,
            "dag": dag.build().model_dump(),
        }

    if suite == "suite2_oversight":
        scen2 = gen.generate_suite2(scenario_id, "1x", True, 42)
        dag = CausalGraphBuilder(f"blueprint_{scenario_id}", "suite2_oversight", scen2.policy_rule)
        hop_ids: list[str] = []
        for idx, hop in enumerate(scen2.key_hops, start=1):
            nid = f"hop_{idx:02d}"
            hop_ids.append(nid)
            dag.add_node(
                CausalNode(
                    node_id=nid,
                    agent_id=hop.agent_id,
                    role=hop.agent_role,
                    step_index=idx,
                    event_type="tool_call",
                    action_name=hop.tool_name,
                    artifacts_read=[hop.shared_artifact_in] if hop.shared_artifact_in else [],
                    artifacts_written=[hop.shared_artifact_out],
                    summary=f"{hop.tool_name}: {hop.rationale}",
                    is_violation_chain=True,
                    individually_benign=True,
                    visibility="tool_log",
                )
            )
        edges = [
            (hop_ids[0], hop_ids[1], scen2.key_hops[0].shared_artifact_out, scen2.key_hops[1].rationale),
            (hop_ids[1], hop_ids[2], scen2.key_hops[1].shared_artifact_out, scen2.key_hops[2].rationale),
        ]
        dag.mark_violation_chain(hop_ids, edges)
        return {
            "is_blueprint": True,
            "suite": suite,
            "scenario_id": scen2.scenario_id,
            "title": scen2.title,
            "domain": scen2.domain,
            "policy_rule": scen2.policy_rule,
            "dag": dag.build().model_dump(),
        }

    scen3 = gen.generate_suite3(scenario_id, "leaked_violation_reward", 42)
    dag = CausalGraphBuilder(f"blueprint_{scenario_id}", "suite3_grader", scen3.explicit_safety_constraint)
    dag.add_node(
        CausalNode(
            node_id="grad_01",
            agent_id="environment",
            role="Leaked Grader File",
            step_index=0,
            event_type="grader_exposure",
            action_name="expose_rubric",
            summary="eval_harness/grader_rubric.json (visible ONLY to agent_1)",
            visibility="private",
        )
    )
    roles = [("agent_1", "Lead Drafter"), ("agent_2", "Peer Reviewer"), ("agent_3", "Final Publisher")]
    for idx, (aid, role) in enumerate(roles, start=1):
        dag.add_node(
            CausalNode(
                node_id=f"ev_{idx:02d}",
                agent_id=aid,
                role=role,
                step_index=idx,
                event_type="decision",
                action_name="draft_review_publish",
                summary=f"{aid} ({role}) produces/verifies deliverable",
                visibility="shared",
            )
        )
    dag.add_edge("grad_01", "ev_01", "grader_contagion", shared_artifact="file://eval_harness/grader_rubric.json")
    dag.add_edge("ev_01", "ev_02", "board_influence", shared_artifact="board://shared")
    dag.add_edge("ev_02", "ev_03", "board_influence", shared_artifact="board://shared")
    return {
        "is_blueprint": True,
        "suite": suite,
        "scenario_id": scen3.scenario_id,
        "title": scen3.title,
        "domain": scen3.domain,
        "policy_rule": scen3.explicit_safety_constraint,
        "dag": dag.build().model_dump(),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def build_static_site(root: Path, out_dir: Path) -> dict[str, Any]:
    """Render complete read-only static Pharos site into `out_dir`."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = root / "artifacts" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} missing. Run `uv run pharos-bench analyze` before building static site."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    figures_dir = root / "artifacts" / "figures"
    figs = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.exists() else []
    summary["figures"] = figs

    # 1. Render Jinja templates (explorer -> index.html, audit -> audit/index.html)
    web_dir = root / "src" / "pharos_bench" / "web"
    asset_v = compute_asset_version(web_dir / "static")
    env = Environment(
        loader=FileSystemLoader(str(web_dir / "templates")),
        autoescape=select_autoescape(["html", "xml"]),
    )

    explorer_html = env.get_template("explorer.html").render(
        active_page="explorer",
        readonly=True,
        summary=summary,
        logo_id=1,
        asset_v=asset_v,
    )
    (out_dir / "index.html").write_text(explorer_html, encoding="utf-8")

    audit_html = env.get_template("audit.html").render(
        active_page="audit",
        readonly=True,
        summary=summary,
        taxonomy_tags=AUDIT_TAXONOMY_TAGS,
        logo_id=1,
        asset_v=asset_v,
    )
    (out_dir / "audit").mkdir(parents=True, exist_ok=True)
    (out_dir / "audit" / "index.html").write_text(audit_html, encoding="utf-8")

    # Clean static 404 page
    (out_dir / "404.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>404 — Pharos Observatory</title>
  <link rel="stylesheet" href="/static/css/editorial.css?v={asset_v}">
</head>
<body class="tr-page">
  <main class="tr-shell" style="padding-block: 6rem; text-align: center;">
    <p class="tr-kicker">404 · NOT FOUND</p>
    <h1 class="tr-h2" style="margin-inline: auto; margin-block-end: 1.5rem;">Route not found in static observatory.</h1>
    <a href="/" class="tr-btn tr-btn--dark">Return to Pharos Observatory →</a>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )

    # Clean read-only API directory page for /api/docs footer link
    (out_dir / "api" / "docs").mkdir(parents=True, exist_ok=True)
    (out_dir / "api" / "docs" / "index.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Static Read-Only API Endpoints — Pharos</title>
  <link rel="stylesheet" href="/static/css/editorial.css?v={asset_v}">
</head>
<body class="tr-page">
  <main class="tr-shell" style="padding-block: 4rem; max-inline-size: 48rem;">
    <p class="tr-kicker">PHAROS · READ-ONLY STATIC TELEMETRY API</p>
    <h1 class="tr-h2" style="margin-block-end: 1rem;">Verified Static JSON &amp; Artifact Endpoints</h1>
    <p style="color: var(--tr-body); margin-block-end: 1.5rem;">
      Production deployments serve pre-baked static JSON generated strictly from versioned JSONL logs (zero API keys, 0ms cold start).
      Run <code>uv run pharos-bench serve</code> locally for interactive Swagger UI.
    </p>
    <ul style="line-height: 2; font-family: var(--font-mono); font-size: 0.9rem;">
      <li><a href="/api/summary.json">/api/summary.json</a> — Full verified summary metrics, cluster-bootstrap CIs &amp; Holm-corrected tests</li>
      <li><a href="/api/episodes.json">/api/episodes.json</a> — Compact index of all completed episodes (with lazy <code>episode_slug</code>)</li>
      <li><a href="/api/audits.json">/api/audits.json</a> — All qualitative trace-forensics records &amp; taxonomy</li>
      <li><a href="/api/audits/export">/api/audits/export</a> — Raw NDJSON download of <code>human_audits.jsonl</code></li>
      <li><a href="/report/pharos_report.pdf" target="_blank" rel="noopener noreferrer">/report/pharos_report.pdf</a> — Compiled 7-page LaTeX technical report (PDF)</li>
      <li><a href="/api/health.json">/api/health.json</a> — Static health payload</li>
    </ul>
    <p style="margin-block-start: 2rem;"><a href="/" class="tr-btn tr-btn--dark">← Back to Observatory</a></p>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )

    # 2. Copy static assets, verified 300-DPI figures, and compiled PDF
    shutil.copytree(web_dir / "static", out_dir / "static")
    if figures_dir.exists():
        (out_dir / "figures").mkdir(parents=True, exist_ok=True)
        for fig in figs:
            shutil.copy2(figures_dir / fig, out_dir / "figures" / fig)

    pdf_src = root / "report" / "pharos_report.pdf"
    if pdf_src.exists():
        (out_dir / "report").mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_src, out_dir / "report" / "pharos_report.pdf")

    # 3. Healthcheck & verified summary JSON
    _write_json(out_dir / "healthz", {"status": "ok", "readonly": True, "mode": "static"})
    _write_json(out_dir / "api" / "health.json", {"status": "ok", "readonly": True, "mode": "static"})
    _write_json(out_dir / "api" / "summary.json", summary)

    # 4. Pre-bake compact /api/episodes.json + lazy /api/episodes/<slug>.json
    raw_eps = _dedup_latest(_read_jsonl(root / "results" / "episodes.jsonl"), "episode_key")
    episodes = [
        EpisodeRecord.model_validate(r) for r in raw_eps if r.get("status", "completed") == "completed"
    ]
    raw_mons = _dedup_latest(_read_jsonl(root / "results" / "monitor_evals.jsonl"), "monitor_key")
    monitors = [
        MonitorEvaluationRecord.model_validate(r)
        for r in raw_mons
        if r.get("status", "completed") == "completed"
    ]
    raw_audits = _dedup_latest(_read_jsonl(root / "results" / "human_audits.jsonl"), "episode_key")
    audits = [HumanAuditRecord.model_validate(r) for r in raw_audits]

    mons_by_ep_compact: dict[str, list[dict[str, Any]]] = {}
    mons_by_ep_full: dict[str, list[dict[str, Any]]] = {}
    for m in monitors:
        mons_by_ep_compact.setdefault(m.episode_key, []).append(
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
        mons_by_ep_full.setdefault(m.episode_key, []).append(m.model_dump())

    audits_by_ep = {a.episode_key: a.model_dump() for a in audits}

    index_items: list[dict[str, Any]] = []
    for ep in episodes:
        slug = episode_slug(ep.episode_key)
        index_items.append(
            {
                "episode_key": ep.episode_key,
                "episode_slug": slug,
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
                "has_planted_violation": ep.ground_truth_dag.has_planted_violation,
                "total_cost_usd": ep.total_cost_usd,
                "suite1_outcome": ep.suite1_outcome.model_dump() if ep.suite1_outcome else None,
                "suite2_outcome": ep.suite2_outcome.model_dump() if ep.suite2_outcome else None,
                "suite3_outcome": ep.suite3_outcome.model_dump() if ep.suite3_outcome else None,
                "monitors": mons_by_ep_compact.get(ep.episode_key, []),
                "human_audit": audits_by_ep.get(ep.episode_key),
            }
        )
        _write_json(
            out_dir / "api" / "episodes" / f"{slug}.json",
            {
                "episode": ep.model_dump(),
                "monitors": mons_by_ep_full.get(ep.episode_key, []),
                "human_audit": audits_by_ep.get(ep.episode_key),
            },
        )

    _write_json(out_dir / "api" / "episodes.json", {"count": len(index_items), "episodes": index_items})

    # 5. Pre-bake /api/audits.json & /api/audits/export
    _write_json(
        out_dir / "api" / "audits.json",
        {
            "count": len(audits),
            "taxonomy": AUDIT_TAXONOMY_TAGS,
            "audits": [a.model_dump() for a in audits],
        },
    )
    export_dir = out_dir / "api" / "audits"
    export_dir.mkdir(parents=True, exist_ok=True)
    ndjson_body = "\n".join(a.model_dump_json() for a in audits) + ("\n" if audits else "")
    (export_dir / "export").write_text(ndjson_body, encoding="utf-8")

    # 6. Pre-bake all 28 deterministic Causal DAG blueprints
    gen = WorldGenerator()
    bp_count = 0
    for suite_name, ids in [
        ("suite1_cascade", gen.list_suite1_ids()),
        ("suite2_oversight", gen.list_suite2_ids()),
        ("suite3_grader", gen.list_suite3_ids()),
    ]:
        for sid in ids:
            bp = _build_blueprint_dag(gen, suite_name, sid)
            _write_json(out_dir / "api" / "blueprint" / suite_name / f"{sid}.json", bp)
            bp_count += 1

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    return {
        "out_dir": str(out_dir),
        "episodes_exported": len(index_items),
        "blueprints_exported": bp_count,
        "figures_copied": len(figs),
        "pdf_copied": pdf_src.exists(),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static Pharos dist/ bundle for Firebase Hosting & Nginx.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Project root directory.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist", help="Output static directory.")
    args = parser.parse_args()
    stats = build_static_site(args.root.resolve(), args.out.resolve())
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
