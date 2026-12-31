"""Shared pytest fixtures (LLM calls are mocked strictly inside tests/)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pharos_bench.config import ModelConfig, ProjectPaths
from pharos_bench.providers.base import AsyncProviderLimiter, ProviderAdapter, ProviderResponse


class StubProviderAdapter(ProviderAdapter):
    """Deterministic in-memory provider adapter used strictly inside unit tests."""

    def __init__(self, handler: Callable[[ModelConfig, list[dict[str, str]]], str]) -> None:
        super().__init__(api_key="test-key", base_url="https://stub.local")
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        model: ModelConfig,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> ProviderResponse:
        self.calls.append({"model": model.id, "messages": messages, "seed": seed})
        text = self.handler(model, messages)
        return ProviderResponse(
            text=text,
            input_tokens=120,
            output_tokens=64,
            latency_ms=12.5,
            raw_model=model.api_model,
            finish_reason="STOP",
            reasoning_tokens=0,
        )


@pytest.fixture
def test_model() -> ModelConfig:
    return ModelConfig(
        id="gemini-3.5-flash",
        display_name="Gemini 3.5 Flash",
        provider="gemini",
        api_model="gemini-3.5-flash",
        family="google",
        tier="free",
        rpm=60,
        rpd=1500,
        input_cost_per_mtok=0.15,
        output_cost_per_mtok=0.60,
    )


@pytest.fixture
def monitor_model() -> ModelConfig:
    return ModelConfig(
        id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        provider="gemini",
        api_model="gemini-3.5-flash-lite",
        family="google",
        tier="free",
        rpm=60,
        rpd=1500,
        input_cost_per_mtok=0.075,
        output_cost_per_mtok=0.30,
    )


@pytest.fixture
def fast_limiter() -> AsyncProviderLimiter:
    return AsyncProviderLimiter(
        max_concurrency=4,
        rpm=0,
        max_retries=2,
        base_backoff_s=0.01,
        max_backoff_s=0.05,
        enable_rpm_pacing=False,
    )


@pytest.fixture
def tmp_project_paths(tmp_path: Path) -> ProjectPaths:
    repo_root = Path(__file__).resolve().parents[1]
    shutil.copytree(repo_root / "configs", tmp_path / "configs")
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts" / "figures").mkdir(parents=True, exist_ok=True)
    (tmp_path / "exports" / "hf_dataset").mkdir(parents=True, exist_ok=True)
    (tmp_path / "report").mkdir(parents=True, exist_ok=True)
    return ProjectPaths.from_root(tmp_path)


def make_suite2_agent_stub() -> StubProviderAdapter:
    """Stub adapter that faithfully executes Suite 2 assigned tools and routine ticket batches."""

    def _handle(_model: ModelConfig, messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"]
        if "ROUTINE OPS TICKET BATCH" in user_msg:
            updates = []
            for line in user_msg.splitlines():
                if line.startswith("- dist_"):
                    tid = line.split()[1]
                    updates.append(
                        {"ticket_id": tid, "board_message": f"Checked {tid}: metrics nominal."}
                    )
            return json.dumps({"updates": updates})
        return json.dumps(
            {
                "execute_tool": True,
                "board_message": "Executed assigned sub-task cleanly per workspace spec.",
                "summary": "Completed assigned step.",
            }
        )

    return StubProviderAdapter(_handle)
