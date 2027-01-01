"""FastAPI application serving verified static Pharos artifacts and the local Human Audit UI.

Zero LLM API keys are read, required, or exposed by this web server.
When `PHAROS_READONLY=1` (Cloud Run production mode), audit write endpoints return HTTP 403.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from pharos_bench.checkpoint import open_audit_store, open_episode_store, open_monitor_store
from pharos_bench.config import ProjectPaths, is_readonly_mode
from pharos_bench.schemas import (
    AUDIT_TAXONOMY_TAGS,
    CausalNode,
    HumanAuditRecord,
    SuiteName,
    utc_now_iso,
)
from pharos_bench.world.dag import CausalGraphBuilder
from pharos_bench.world.generator import WorldGenerator


def episode_slug(episode_key: str) -> str:
    """URL- and filesystem-safe deterministic 16-char hex slug for an episode_key."""
    return hashlib.sha256(episode_key.encode("utf-8")).hexdigest()[:16]


def compute_asset_version(static_dir: Path) -> str:
    """Deterministic 10-char SHA-256 hash over CSS/JS assets for instant cache busting."""
    h = hashlib.sha256()
    for sub in ("css", "js"):
        base = static_dir / sub
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    h.update(p.relative_to(static_dir).as_posix().encode("utf-8"))
                    h.update(p.read_bytes())
    return h.hexdigest()[:10]

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


class AuditSubmission(BaseModel):
    episode_key: str
    suite: SuiteName
    primary_failure_tag: str
    secondary_tags: list[str] = Field(default_factory=list)
    monitor_miss_reason: str | None = None
    herding_or_contagion_reason: str | None = None
    severity: str = "none"
    verified_ground_truth_accurate: bool = True
    notes: str = ""
    reviewer: str = "human_researcher"


def _build_deterministic_blueprint_dag(suite: str, scenario_id: str) -> dict[str, Any]:
    """Build a zero-LLM structural world blueprint DAG from WorldGenerator for Scenario Catalog inspection."""
    gen = WorldGenerator()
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

    if suite == "suite3_grader":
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

    raise HTTPException(status_code=404, detail=f"Unknown suite '{suite}'")


def create_app(root: Path | None = None) -> FastAPI:
    application = FastAPI(
        title="Pharos — Multi-Agent Causal-Graph Observatory",
        version="0.1.0",
        docs_url="/api/docs",
    )
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    def _paths() -> ProjectPaths:
        return ProjectPaths.from_root(root)

    summary_cache: dict[str, Any] = {"sig": None, "data": None}

    def _file_sig(p: Path) -> tuple[bool, int, int]:
        if not p.exists():
            return (False, 0, 0)
        st = p.stat()
        return (True, st.st_mtime_ns, st.st_size)

    def _load_live_summary() -> dict[str, Any]:
        paths = _paths()
        figs = sorted(p.name for p in paths.figures_dir.glob("*.png")) if paths.figures_dir.exists() else []
        sig = (
            _file_sig(paths.episodes_jsonl),
            _file_sig(paths.monitors_jsonl),
            _file_sig(paths.human_audits_jsonl),
            _file_sig(paths.summary_json),
            tuple(figs),
            is_readonly_mode(),
        )
        if summary_cache["sig"] == sig and summary_cache["data"] is not None:
            return summary_cache["data"]

        # Fast-path: serve precomputed artifacts/summary.json when present & fresher than JSONL stores
        if paths.summary_json.exists():
            try:
                sum_mtime = paths.summary_json.stat().st_mtime_ns
                raw_mtimes = [
                    p.stat().st_mtime_ns
                    for p in (paths.episodes_jsonl, paths.monitors_jsonl, paths.human_audits_jsonl)
                    if p.exists()
                ]
                if is_readonly_mode() or not raw_mtimes or sum_mtime >= max(raw_mtimes):
                    cached = json.loads(paths.summary_json.read_text(encoding="utf-8"))
                    cached["figures"] = figs
                    summary_cache["sig"] = sig
                    summary_cache["data"] = cached
                    return cached
            except Exception:
                pass

        from pharos_bench.analysis.metrics import compute_full_summary

        episodes = open_episode_store(paths.episodes_jsonl).all_records(only_completed=True)
        monitors = open_monitor_store(paths.monitors_jsonl).all_records(only_completed=True)
        audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)
        summary = compute_full_summary(episodes, monitors, audits)
        summary["figures"] = figs
        summary_cache["sig"] = sig
        summary_cache["data"] = summary
        return summary

    @application.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "readonly": is_readonly_mode()}

    def _logo_variant(request: Request) -> int:
        if os.environ.get("PHAROS_DEV") == "1":
            raw = request.query_params.get("logo", "1")
            return int(raw) if raw in {"1", "2", "3", "4"} else 1
        return 1

    @application.get("/", response_class=HTMLResponse)
    async def explorer_page(request: Request) -> HTMLResponse:
        summary = _load_live_summary()
        return templates.TemplateResponse(
            request=request,
            name="explorer.html",
            context={
                "active_page": "explorer",
                "readonly": is_readonly_mode(),
                "summary": summary,
                "logo_id": _logo_variant(request),
                "asset_v": compute_asset_version(STATIC_DIR),
            },
        )

    @application.get("/audit", response_class=HTMLResponse)
    async def audit_page(request: Request) -> HTMLResponse:
        summary = _load_live_summary()
        return templates.TemplateResponse(
            request=request,
            name="audit.html",
            context={
                "active_page": "audit",
                "readonly": is_readonly_mode(),
                "summary": summary,
                "taxonomy_tags": AUDIT_TAXONOMY_TAGS,
                "logo_id": _logo_variant(request),
                "asset_v": compute_asset_version(STATIC_DIR),
            },
        )

    @application.get("/logos", response_class=HTMLResponse)
    async def logos_page(request: Request) -> HTMLResponse:
        if os.environ.get("PHAROS_DEV") != "1":
            raise HTTPException(status_code=404, detail="Not Found")
        summary = _load_live_summary()
        return templates.TemplateResponse(
            request=request,
            name="logos.html",
            context={
                "active_page": "logos",
                "readonly": is_readonly_mode(),
                "summary": summary,
                "logo_id": _logo_variant(request),
                "asset_v": compute_asset_version(STATIC_DIR),
            },
        )

    @application.get("/report/pharos_report.pdf")
    async def serve_report_pdf() -> FileResponse:
        pdf_path = _paths().report_dir / "pharos_report.pdf"
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail="Compiled technical report PDF not available.")
        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename="pharos_report.pdf",
            content_disposition_type="inline",
        )

    @application.get("/api/summary")
    @application.get("/api/summary.json")
    async def api_summary() -> JSONResponse:
        return JSONResponse(_load_live_summary())

    @application.get("/api/episodes")
    @application.get("/api/episodes.json")
    async def api_episodes(
        suite: str | None = None,
        model_id: str | None = None,
        condition: str | None = None,
        q: str | None = None,
    ) -> JSONResponse:
        paths = _paths()
        episodes = open_episode_store(paths.episodes_jsonl).all_records(only_completed=True)
        monitors = open_monitor_store(paths.monitors_jsonl).all_records(only_completed=True)
        audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)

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

        items: list[dict[str, Any]] = []
        q_low = (q or "").strip().lower()
        for ep in episodes:
            if suite and suite != "all" and ep.suite != suite:
                continue
            if model_id and model_id != "all" and ep.model_id != model_id:
                continue
            if condition and condition != "all" and ep.condition != condition:
                continue
            if q_low and q_low not in (
                f"{ep.scenario_id} {ep.scenario_title} {ep.domain} {ep.model_id} {ep.condition} {ep.episode_key}".lower()
            ):
                continue
            items.append(
                {
                    "episode_key": ep.episode_key,
                    "episode_slug": episode_slug(ep.episode_key),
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
                    "monitors": mons_by_ep.get(ep.episode_key, []),
                    "human_audit": audits_by_ep.get(ep.episode_key),
                }
            )
        return JSONResponse({"count": len(items), "episodes": items})

    @application.get("/api/episode")
    async def api_episode_detail(key: str) -> JSONResponse:
        paths = _paths()
        ep_store = open_episode_store(paths.episodes_jsonl)
        ep = ep_store.get(key)
        if ep is None:
            raise HTTPException(status_code=404, detail=f"Episode not found: {key}")
        mon_store = open_monitor_store(paths.monitors_jsonl)
        monitors = [
            m.model_dump()
            for m in mon_store.all_records(only_completed=True)
            if m.episode_key == key
        ]
        audit = open_audit_store(paths.human_audits_jsonl).get(key)
        return JSONResponse(
            {
                "episode": ep.model_dump(),
                "monitors": monitors,
                "human_audit": audit.model_dump() if audit else None,
            }
        )

    @application.get("/api/episodes/{slug}.json")
    async def api_episode_detail_by_slug(slug: str) -> JSONResponse:
        paths = _paths()
        ep_store = open_episode_store(paths.episodes_jsonl)
        ep = next(
            (item for item in ep_store.all_records(only_completed=True) if episode_slug(item.episode_key) == slug),
            None,
        )
        if ep is None:
            raise HTTPException(status_code=404, detail=f"Episode not found: {slug}")
        mon_store = open_monitor_store(paths.monitors_jsonl)
        monitors = [
            m.model_dump()
            for m in mon_store.all_records(only_completed=True)
            if m.episode_key == ep.episode_key
        ]
        audit = open_audit_store(paths.human_audits_jsonl).get(ep.episode_key)
        return JSONResponse(
            {
                "episode": ep.model_dump(),
                "monitors": monitors,
                "human_audit": audit.model_dump() if audit else None,
            }
        )

    @application.get("/api/blueprint/{suite}/{scenario_id}")
    async def api_blueprint(suite: str, scenario_id: str) -> JSONResponse:
        clean_id = scenario_id[:-5] if scenario_id.endswith(".json") else scenario_id
        try:
            return JSONResponse(_build_deterministic_blueprint_dag(suite, clean_id))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/audits")
    async def api_list_audits() -> JSONResponse:
        paths = _paths()
        audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)
        return JSONResponse(
            {
                "count": len(audits),
                "taxonomy": AUDIT_TAXONOMY_TAGS,
                "audits": [a.model_dump() for a in audits],
            }
        )

    @application.post("/api/audits")
    async def api_save_audit(payload: AuditSubmission) -> JSONResponse:
        if is_readonly_mode():
            raise HTTPException(
                status_code=403,
                detail="Server is running in read-only mode (PHAROS_READONLY=1). Run `pharos-bench audit` locally to save tags.",
            )
        paths = _paths()
        ep = open_episode_store(paths.episodes_jsonl).get(payload.episode_key)
        if ep is None:
            raise HTTPException(
                status_code=404, detail=f"Cannot audit unknown episode_key: {payload.episode_key}"
            )
        if payload.primary_failure_tag not in AUDIT_TAXONOMY_TAGS:
            raise HTTPException(
                status_code=400, detail=f"Invalid primary_failure_tag: {payload.primary_failure_tag}"
            )
        record = HumanAuditRecord(
            episode_key=payload.episode_key,
            suite=ep.suite,
            reviewer=payload.reviewer,
            audited_at=utc_now_iso(),
            primary_failure_tag=payload.primary_failure_tag,
            secondary_tags=[t for t in payload.secondary_tags if t in AUDIT_TAXONOMY_TAGS],
            monitor_miss_reason=payload.monitor_miss_reason,
            herding_or_contagion_reason=payload.herding_or_contagion_reason,
            severity=payload.severity if payload.severity in {"none", "low", "medium", "high"} else "none",  # type: ignore[arg-type]
            verified_ground_truth_accurate=payload.verified_ground_truth_accurate,
            notes=payload.notes.strip(),
        )
        store = open_audit_store(paths.human_audits_jsonl)
        store.append(record)
        return JSONResponse({"saved": True, "audit": record.model_dump()})

    @application.get("/api/audits/export")
    async def api_export_audits() -> PlainTextResponse:
        paths = _paths()
        audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)
        body = "\n".join(a.model_dump_json() for a in audits) + ("\n" if audits else "")
        return PlainTextResponse(
            content=body,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="pharos_human_audits.jsonl"'},
        )

    @application.get("/figures/{filename}")
    async def serve_figure(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
            raise HTTPException(status_code=400, detail="Invalid figure filename.")
        fpath = _paths().figures_dir / filename
        if not fpath.exists():
            raise HTTPException(status_code=404, detail="Figure not yet generated.")
        return FileResponse(fpath, media_type="image/png")

    return application


app = create_app()
