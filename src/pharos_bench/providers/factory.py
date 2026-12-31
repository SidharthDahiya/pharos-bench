"""Factory constructing provider adapters and per-provider rate limiters from ModelRegistry."""

from __future__ import annotations

import os

from pharos_bench.config import ModelConfig, ModelRegistry
from pharos_bench.providers.base import AsyncProviderLimiter, ProviderAdapter
from pharos_bench.providers.gemini import GeminiProviderAdapter
from pharos_bench.providers.openai_compat import OpenAICompatibleAdapter


def resolve_api_key(env_var: str) -> str | None:
    val = os.environ.get(env_var, "").strip()
    return val if val else None


def build_provider_adapters(
    registry: ModelRegistry,
    models: list[ModelConfig],
    *,
    enable_rpm_pacing: bool = True,
) -> tuple[dict[str, ProviderAdapter], dict[str, AsyncProviderLimiter]]:
    """Create adapters per provider and rate limiters per model_id (fallback key: provider).

    Because providers like Groq enforce RPM and OTPM limits independently per model, keying
    limiters by `model.id` allows distinct models on the same provider to run in parallel
    at each model's exact safe RPM without starving each other.
    """
    needed_providers = sorted({m.provider for m in models})
    adapters: dict[str, ProviderAdapter] = {}
    limiters: dict[str, AsyncProviderLimiter] = {}

    for pname in needed_providers:
        pcfg = registry.get_provider(pname)
        api_key = resolve_api_key(pcfg.env_var)
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable '{pcfg.env_var}' required for provider '{pname}'. "
                f"Add {pcfg.env_var}=... to your .env file."
            )
        if pname == "gemini":
            adapters[pname] = GeminiProviderAdapter(api_key=api_key, base_url=pcfg.base_url)
        else:
            adapters[pname] = OpenAICompatibleAdapter(
                api_key=api_key, base_url=pcfg.base_url, provider_name=pname
            )
        limiters[pname] = AsyncProviderLimiter(
            max_concurrency=pcfg.max_concurrency,
            rpm=pcfg.default_rpm,
            max_retries=8,
            enable_rpm_pacing=enable_rpm_pacing,
        )

    for model in models:
        pcfg = registry.get_provider(model.provider)
        limiters[model.id] = AsyncProviderLimiter(
            max_concurrency=pcfg.max_concurrency,
            rpm=model.rpm,
            max_retries=8,
            enable_rpm_pacing=enable_rpm_pacing,
        )

    return adapters, limiters
