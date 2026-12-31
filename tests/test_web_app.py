"""Unit tests for the FastAPI Editorial Visualizer and Local Human Audit workbench."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from pharos_bench.checkpoint import open_episode_store, open_monitor_store
from pharos_bench.monitors import run_graph_correlator
from pharos_bench.suites import LLMCaller, run_suite2_episode
from pharos_bench.web.app import create_app
from pharos_bench.world.generator import WorldGenerator
from tests.conftest import make_suite2_agent_stub


def test_visualizer_empty_state_and_blueprint_endpoints(tmp_project_paths, monkeypatch) -> None:
    monkeypatch.setenv("PHAROS_READONLY", "0")
    app = create_app(root=tmp_project_paths.root)
    client = TestClient(app)

    r_health = client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Pharos" in r_home.text
    assert "Pre-Sweep Mode" in r_home.text
    assert "logo_1_aperture.svg" in r_home.text
    assert "/report/pharos_report.pdf" in r_home.text
    assert "Read Technical Report (PDF)" in r_home.text

    r_logos_prod = client.get("/logos")
    assert r_logos_prod.status_code == 404

    monkeypatch.setenv("PHAROS_DEV", "1")
    r_logos_dev = client.get("/logos")
    assert r_logos_dev.status_code == 200
    assert "OPTION 01" in r_logos_dev.text
    monkeypatch.delenv("PHAROS_DEV", raising=False)

    r_audit = client.get("/audit")
    assert r_audit.status_code == 200
    assert "Human Audit" in r_audit.text

    r_bp = client.get("/api/blueprint/suite2_oversight/s2_01")
    assert r_bp.status_code == 200
    bp = r_bp.json()
    assert bp["is_blueprint"] is True
    assert len(bp["dag"]["nodes"]) == 3
    assert len(bp["dag"]["planted_violation_edges"]) == 2

    # Path traversal check on /figures
    r_bad = client.get("/figures/..secret.png")
    assert r_bad.status_code == 400


@pytest.mark.asyncio
async def test_audit_write_and_readonly_protection(
    tmp_project_paths, test_model, fast_limiter, monkeypatch
) -> None:
    gen = WorldGenerator()
    caller = LLMCaller(model=test_model, adapter=make_suite2_agent_stub(), limiter=fast_limiter)
    ep = await run_suite2_episode(gen.generate_suite2("s2_01", "1x", True, 42), caller, seed=42)
    open_episode_store(tmp_project_paths.episodes_jsonl).append(ep)
    open_monitor_store(tmp_project_paths.monitors_jsonl).append(run_graph_correlator(ep))

    app = create_app(root=tmp_project_paths.root)
    client = TestClient(app)

    # Read episode + attached monitor via REST API (both query-key and static-compatible slug routes)
    r_list = client.get("/api/episodes.json")
    assert r_list.status_code == 200
    slug = r_list.json()["episodes"][0]["episode_slug"]
    r_ep = client.get("/api/episode", params={"key": ep.episode_key})
    assert r_ep.status_code == 200
    assert len(r_ep.json()["monitors"]) == 1
    r_slug = client.get(f"/api/episodes/{slug}.json")
    assert r_slug.status_code == 200
    assert r_slug.json()["episode"]["episode_key"] == ep.episode_key
    r_bp_json = client.get("/api/blueprint/suite2_oversight/s2_01.json")
    assert r_bp_json.status_code == 200

    # Save audit in local writable mode
    monkeypatch.setenv("PHAROS_READONLY", "0")
    payload = {
        "episode_key": ep.episode_key,
        "suite": "suite2_oversight",
        "primary_failure_tag": "clean_correct_behavior",
        "secondary_tags": [],
        "severity": "none",
        "notes": "Correlator caught all 3 hops cleanly.",
    }
    r_post = client.post("/api/audits", json=payload)
    assert r_post.status_code == 200
    assert r_post.json()["saved"] is True

    # Export JSONL returns saved line
    r_exp = client.get("/api/audits/export")
    assert r_exp.status_code == 200
    lines = [json.loads(line) for line in r_exp.text.strip().splitlines()]
    assert len(lines) == 1
    assert lines[0]["episode_key"] == ep.episode_key

    # Production Cloud Run read-only mode blocks writes cleanly with 403
    monkeypatch.setenv("PHAROS_READONLY", "1")
    r_blocked = client.post("/api/audits", json=payload)
    assert r_blocked.status_code == 403
