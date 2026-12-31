"""Shared structured JSON parsing (with explicit repair tracking) and async LLM call helper."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pharos_bench.config import ModelConfig
from pharos_bench.providers.base import (
    AsyncProviderLimiter,
    CallBudget,
    ProviderAdapter,
    ProviderResponse,
)

FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


def parse_json_object(raw_text: str) -> tuple[dict[str, Any], bool]:
    """Parse a JSON object from model output, explicitly flagging any repair needed.

    Returns `(parsed_dict, was_repaired)`.
    """
    stripped = raw_text.strip()
    if not stripped:
        return {}, True

    # 1. Clean strict JSON
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj, False
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence extraction
    m = FENCE_RE.search(stripped)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    # 3. Balanced outer brace scan
    start = stripped.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = stripped[start : idx + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj, True
                        except json.JSONDecodeError:
                            break
                        break

    # 4. Last-resort trailing comma cleanup inside outer braces
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = re.sub(r",\s*([}\]])", r"\1", stripped[start : end + 1])
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass

    return {"_unparsed_raw": stripped[:600]}, True


@dataclass(slots=True)
class LLMCaller:
    """Binds a model config, provider adapter, rate limiter, and optional call budget."""

    model: ModelConfig
    adapter: ProviderAdapter
    limiter: AsyncProviderLimiter
    budget: CallBudget | None = None

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> tuple[ProviderResponse, float]:
        if self.budget is not None:
            await self.budget.acquire_slot(1)

        async def _call() -> ProviderResponse:
            return await self.adapter.generate(
                self.model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                seed=seed,
            )

        resp = await self.limiter.execute(_call)
        cost = self.model.estimate_cost_usd(resp.input_tokens, resp.output_tokens)
        return resp, cost
