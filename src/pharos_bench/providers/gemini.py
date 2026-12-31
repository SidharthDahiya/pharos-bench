"""Async Google GenAI (Gemini API) adapter using httpx against the v1beta REST endpoint."""

from __future__ import annotations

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


class GeminiProviderAdapter(ProviderAdapter):
    """Free-tier-first Google Gemini API adapter (GEMINI_API_KEY)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_s: float = 150.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, timeout_s=timeout_s)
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
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            text = msg["content"]
            if role == "system":
                system_parts.append({"text": text})
            else:
                mapped_role = "model" if role == "assistant" else "user"
                contents.append({"role": mapped_role, "parts": [{"text": text}]})

        generation_config: dict[str, Any] = {
            "temperature": model.temperature if temperature is None else temperature,
            "maxOutputTokens": model.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode and model.supports_json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{self.base_url}/models/{model.api_model}:generateContent"
        start = time.perf_counter()
        try:
            resp = await self._client.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise TransientProviderError(f"Gemini network/timeout error: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code == 429:
            retry_after = parse_retry_after(resp.headers.get("retry-after"))
            raise RateLimitError(
                f"Gemini 429: {resp.text[:300]}",
                retry_after_seconds=retry_after,
                is_daily_quota=looks_like_daily_quota(resp.text),
            )
        if resp.status_code >= 500:
            raise TransientProviderError(
                f"Gemini {resp.status_code}: {resp.text[:300]}", status_code=resp.status_code
            )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Gemini {resp.status_code}: {resp.text[:300]}", status_code=resp.status_code
            )

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise TransientProviderError(f"Gemini returned empty candidates: {str(data)[:250]}")

        first = candidates[0]
        parts = first.get("content", {}).get("parts", [])
        visible_chunks = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and "text" in p and not p.get("thought", False)
        ]
        if not visible_chunks:
            visible_chunks = [
                p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p
            ]
        text = "".join(visible_chunks).strip()
        if not text:
            raise TransientProviderError("Gemini returned empty text")

        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount", 0))
        visible_out = int(usage.get("candidatesTokenCount", 0))
        thought_tok = int(usage.get("thoughtsTokenCount", 0))

        return ProviderResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=visible_out + thought_tok,
            latency_ms=latency_ms,
            raw_model=data.get("modelVersion", model.api_model),
            finish_reason=first.get("finishReason"),
            reasoning_tokens=thought_tok,
        )
