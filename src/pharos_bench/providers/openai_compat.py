"""Async OpenAI-compatible provider adapter supporting Groq free tier and OpenRouter (free + paid)."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from pharos_bench.config import ModelConfig
from pharos_bench.providers.base import (
    ProviderAdapter,
    ProviderError,
    ProviderResponse,
    RateLimitError,
    TransientProviderError,
    looks_like_daily_quota,
    parse_retry_after,
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def strip_reasoning_tags(text: str) -> str:
    """Remove inline <think>...</think> reasoning blocks emitted by Qwen / DeepSeek reasoning models."""
    cleaned = THINK_TAG_RE.sub("", text).strip()
    return cleaned if cleaned else text.strip()


class OpenAICompatibleAdapter(ProviderAdapter):
    """Async adapter for Groq (GROQ_API_KEY) and OpenRouter (OPENROUTER_API_KEY)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        provider_name: str,
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout_s=timeout_s)
        self.provider_name = provider_name
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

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
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/SidharthDahiya/pharos-bench"
            headers["X-Title"] = "pharos-bench"

        payload: dict[str, Any] = {
            "model": model.api_model,
            "messages": messages,
            "temperature": model.temperature if temperature is None else temperature,
            "max_tokens": model.max_tokens if max_tokens is None else max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if json_mode and model.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload, headers=headers)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise TransientProviderError(
                f"{self.provider_name} network/timeout error: {exc}"
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code == 429:
            retry_after = parse_retry_after(resp.headers.get("retry-after"))
            raise RateLimitError(
                f"{self.provider_name} 429: {resp.text[:300]}",
                retry_after_seconds=retry_after,
                is_daily_quota=looks_like_daily_quota(resp.text),
            )
        if resp.status_code >= 500:
            raise TransientProviderError(
                f"{self.provider_name} {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"{self.provider_name} {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise TransientProviderError(f"{self.provider_name} returned empty choices")

        message = choices[0].get("message") or {}
        raw_content = (message.get("content") or "").strip()
        if not raw_content:
            raise TransientProviderError(f"{self.provider_name} returned empty content")

        cleaned_text = strip_reasoning_tags(raw_content)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        details = usage.get("completion_tokens_details") or {}
        reasoning_tok = int(details.get("reasoning_tokens", 0) or 0)

        return ProviderResponse(
            text=cleaned_text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            raw_model=data.get("model", model.api_model),
            finish_reason=choices[0].get("finish_reason"),
            reasoning_tokens=reasoning_tok,
        )
