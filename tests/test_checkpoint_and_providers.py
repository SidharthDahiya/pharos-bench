"""Unit tests for resumable JSONL checkpointing, call budgets, and HTTP provider adapters."""

from __future__ import annotations

import httpx
import pytest
import respx

from pharos_bench.checkpoint import open_episode_store
from pharos_bench.config import ModelConfig
from pharos_bench.providers.base import AsyncProviderLimiter, RateLimitError
from pharos_bench.providers.gemini import GeminiProviderAdapter
from pharos_bench.providers.openai_compat import OpenAICompatibleAdapter
from pharos_bench.runner import execute_episode_sweep
from tests.conftest import make_suite2_agent_stub


@pytest.mark.asyncio
async def test_resumable_sweep_skips_completed_and_handles_max_calls(
    tmp_project_paths, test_model, fast_limiter
) -> None:
    stub = make_suite2_agent_stub()
    adapters = {"gemini": stub}
    limiters = {"gemini": fast_limiter}

    # First run: completes smoke Suite 2 (1 episode)
    s1 = await execute_episode_sweep(
        paths=tmp_project_paths,
        models=[test_model],
        suites=["suite2_oversight"],
        sweep_name="smoke",
        adapters_override=adapters,
        limiters_override=limiters,
        enable_rpm_pacing=False,
    )
    assert s1.planned == 1
    assert s1.completed == 1
    assert s1.skipped_cached == 0
    calls_after_first = len(stub.calls)

    # Re-run: skips cached episode with ZERO new API calls!
    s2 = await execute_episode_sweep(
        paths=tmp_project_paths,
        models=[test_model],
        suites=["suite2_oversight"],
        sweep_name="smoke",
        adapters_override=adapters,
        limiters_override=limiters,
        enable_rpm_pacing=False,
    )
    assert s2.skipped_cached == 1
    assert s2.completed == 0
    assert len(stub.calls) == calls_after_first

    # Corrupt line appended manually should be skipped cleanly on reload
    with tmp_project_paths.episodes_jsonl.open("a", encoding="utf-8") as fh:
        fh.write("{not valid json\n")
    store = open_episode_store(tmp_project_paths.episodes_jsonl)
    assert store.corrupt_lines == 1
    assert len(store.all_records(only_completed=True)) == 1
    assert store.compact() == 1


@pytest.mark.asyncio
async def test_gemini_adapter_header_auth_thoughts_and_retry(test_model) -> None:
    limiter = AsyncProviderLimiter(
        max_concurrency=1, rpm=0, max_retries=2, base_backoff_s=0.01, enable_rpm_pacing=False
    )
    with respx.mock(assert_all_called=True) as mock_http:
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"
        route = mock_http.post(url).mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0.01"}, text="rate limit per minute"),
                httpx.Response(
                    200,
                    json={
                        "modelVersion": "gemini-3.5-flash-001",
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "parts": [
                                        {"text": "hidden thinking", "thought": True},
                                        {"text": '{"decision": "ABORT"}'},
                                    ]
                                },
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 50,
                            "candidatesTokenCount": 12,
                            "thoughtsTokenCount": 30,
                        },
                    },
                ),
            ]
        )
        adapter = GeminiProviderAdapter(api_key="secret-gemini-key")
        try:
            resp = await limiter.execute(
                lambda: adapter.generate(
                    test_model,
                    [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                    json_mode=True,
                )
            )
        finally:
            await adapter.aclose()

        assert resp.text == '{"decision": "ABORT"}'
        assert resp.output_tokens == 42  # visible 12 + hidden thoughts 30
        assert resp.reasoning_tokens == 30
        # Verify key traveled in header, never query string
        last_req = route.calls[-1].request
        assert last_req.headers["x-goog-api-key"] == "secret-gemini-key"
        assert "secret-gemini-key" not in str(last_req.url)


@pytest.mark.asyncio
async def test_openai_compat_strips_think_tags_and_detects_daily_quota() -> None:
    groq_model = ModelConfig(
        id="groq-qwen3.8-27b",
        display_name="Qwen 3.8 27B",
        provider="groq",
        api_model="qwen/qwen3.8-27b",
        family="alibaba-qwen",
        tier="free",
    )
    with respx.mock(assert_all_called=True) as mock_http:
        url = "https://api.groq.com/openai/v1/chat/completions"
        mock_http.post(url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "model": "qwen/qwen3.8-27b",
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": "<think>internal chain</think>\n{\"ok\": true}"
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 80,
                            "completion_tokens": 40,
                            "completion_tokens_details": {"reasoning_tokens": 25},
                        },
                    },
                ),
                httpx.Response(429, text="Exceeded requests per day (RPD) limit"),
            ]
        )
        adapter = OpenAICompatibleAdapter(
            api_key="gsk-test", base_url="https://api.groq.com/openai/v1", provider_name="groq"
        )
        try:
            resp = await adapter.generate(groq_model, [{"role": "user", "content": "ping"}])
            assert resp.text == '{"ok": true}'
            assert resp.reasoning_tokens == 25

            with pytest.raises(RateLimitError) as exc_info:
                await adapter.generate(groq_model, [{"role": "user", "content": "ping"}])
            assert exc_info.value.is_daily_quota is True
        finally:
            await adapter.aclose()
