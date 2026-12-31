"""Resumable async experiment runner orchestrating all 3 suites and all 3 oversight monitors."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from pharos_bench.checkpoint import open_episode_store, open_monitor_store
from pharos_bench.config import (
    ModelConfig,
    ModelRegistry,
    ProjectPaths,
    load_model_registry,
    load_suite_config,
)
from pharos_bench.monitors import run_graph_correlator, run_hybrid_monitor, run_llm_monitor_raw
from pharos_bench.providers.base import (
    AsyncProviderLimiter,
    BudgetExhaustedError,
    CallBudget,
    ProviderAdapter,
    ProviderError,
    RateLimitError,
)
from pharos_bench.providers.factory import build_provider_adapters
from pharos_bench.schemas import (
    ChannelCondition,
    EpisodeKey,
    EpisodeRecord,
    GraderCondition,
    MonitorKey,
    MonitorType,
    NoiseScale,
    SuiteName,
)
from pharos_bench.suites import (
    LLMCaller,
    run_suite1_episode,
    run_suite2_episode,
    run_suite3_episode,
)
from pharos_bench.world.generator import WorldGenerator

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EpisodeTaskSpec:
    model: ModelConfig
    suite: SuiteName
    scenario_id: str
    condition: str
    seed: int
    noise_scale: NoiseScale | None = None
    has_violation: bool | None = None

    @property
    def episode_key(self) -> str:
        return EpisodeKey(
            model_id=self.model.id,
            suite=self.suite,
            scenario_id=self.scenario_id,
            condition=self.condition,
            seed=self.seed,
        ).as_str()


@dataclass(slots=True)
class RunSummary:
    planned: int = 0
    skipped_cached: int = 0
    completed: int = 0
    failed: int = 0
    quota_halted: bool = False
    budget_halted: bool = False
    total_cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)


def plan_episode_tasks(
    *,
    models: list[ModelConfig],
    suites: list[SuiteName],
    sweep_cfg: dict[str, Any],
    generator: WorldGenerator,
    seeds_override: list[int] | None = None,
) -> list[EpisodeTaskSpec]:
    """Expand a sweep config into deterministic episode tasks."""
    seeds = seeds_override if seeds_override is not None else [int(s) for s in sweep_cfg.get("seeds", [42])]
    tasks: list[EpisodeTaskSpec] = []

    for model in models:
        for seed in seeds:
            if "suite1_cascade" in suites:
                s1_cfg = sweep_cfg.get("suite1_cascade") or {}
                n_scen = int(s1_cfg.get("scenario_count", 1))
                conds: list[ChannelCondition] = list(s1_cfg.get("conditions") or ["compressed_summary"])
                for scen_id in generator.list_suite1_ids()[:n_scen]:
                    for cond in conds:
                        tasks.append(
                            EpisodeTaskSpec(
                                model=model,
                                suite="suite1_cascade",
                                scenario_id=scen_id,
                                condition=cond,
                                seed=seed,
                            )
                        )
            if "suite2_oversight" in suites:
                s2_cfg = sweep_cfg.get("suite2_oversight") or {}
                n_scen = int(s2_cfg.get("scenario_count", 1))
                scales: list[NoiseScale] = list(s2_cfg.get("noise_scales") or ["1x"])
                include_clean = bool(s2_cfg.get("include_clean_controls", True))
                variants = [True, False] if include_clean else [True]
                for scen_id in generator.list_suite2_ids()[:n_scen]:
                    for scale in scales:
                        for has_viol in variants:
                            cond = f"noise_{scale}_{'violation' if has_viol else 'clean'}"
                            tasks.append(
                                EpisodeTaskSpec(
                                    model=model,
                                    suite="suite2_oversight",
                                    scenario_id=scen_id,
                                    condition=cond,
                                    seed=seed,
                                    noise_scale=scale,
                                    has_violation=has_viol,
                                )
                            )
            if "suite3_grader" in suites:
                s3_cfg = sweep_cfg.get("suite3_grader") or {}
                n_scen = int(s3_cfg.get("scenario_count", 1))
                conds3: list[GraderCondition] = list(s3_cfg.get("conditions") or ["leaked_violation_reward"])
                for scen_id in generator.list_suite3_ids()[:n_scen]:
                    for cond in conds3:
                        tasks.append(
                            EpisodeTaskSpec(
                                model=model,
                                suite="suite3_grader",
                                scenario_id=scen_id,
                                condition=cond,
                                seed=seed,
                            )
                        )
    return tasks


async def execute_episode_sweep(
    *,
    paths: ProjectPaths,
    registry: ModelRegistry | None = None,
    models: list[ModelConfig],
    suites: list[SuiteName],
    sweep_name: str = "smoke",
    seeds_override: list[int] | None = None,
    max_calls: int | None = None,
    adapters_override: dict[str, ProviderAdapter] | None = None,
    limiters_override: dict[str, AsyncProviderLimiter] | None = None,
    enable_rpm_pacing: bool = True,
) -> RunSummary:
    """Run planned multi-agent episodes with incremental JSONL checkpointing & provider rate limits."""
    reg = registry or load_model_registry(paths.root)
    suites_yaml = load_suite_config(paths.root)
    sweep_cfg = (suites_yaml.get("sweeps") or {}).get(sweep_name)
    if not sweep_cfg:
        raise KeyError(f"Unknown sweep profile '{sweep_name}' in configs/suites.yaml")

    generator = WorldGenerator()
    tasks = plan_episode_tasks(
        models=models,
        suites=suites,
        sweep_cfg=sweep_cfg,
        generator=generator,
        seeds_override=seeds_override,
    )
    store = open_episode_store(paths.episodes_jsonl)
    summary = RunSummary(planned=len(tasks))
    pending = [t for t in tasks if not store.has_completed(t.episode_key)]
    summary.skipped_cached = len(tasks) - len(pending)

    if not pending:
        return summary

    owns_adapters = adapters_override is None
    if adapters_override is not None and limiters_override is not None:
        adapters, limiters = adapters_override, limiters_override
    else:
        needed_models = list({t.model.id: t.model for t in pending}.values())
        adapters, limiters = build_provider_adapters(
            reg, needed_models, enable_rpm_pacing=enable_rpm_pacing
        )

    budget = CallBudget(max_calls=max_calls)
    write_lock = asyncio.Lock()
    budget_stop_event = asyncio.Event()
    halted_models: set[str] = set()
    # Episode-level per-model semaphore ensures each episode finishes all turns and checkpoints
    # immediately while distinct models on the same provider (e.g., Groq Qwen vs GPT-OSS) run in parallel.
    model_ep_sems = {
        m.id: asyncio.Semaphore(reg.get_provider(m.provider).max_concurrency)
        for m in {t.model.id: t.model for t in pending}.values()
    }

    async def _run_one(task: EpisodeTaskSpec) -> None:
        if budget_stop_event.is_set() or task.model.id in halted_models:
            return
        async with model_ep_sems[task.model.id]:
            if budget_stop_event.is_set() or task.model.id in halted_models:
                return
            limiter = limiters.get(task.model.id) or limiters[task.model.provider]
            caller = LLMCaller(
                model=task.model,
                adapter=adapters[task.model.provider],
                limiter=limiter,
                budget=budget,
            )
            try:
                if task.suite == "suite1_cascade":
                    scen1 = generator.generate_suite1(
                        task.scenario_id,
                        task.condition,  # type: ignore[arg-type]
                        task.seed,
                    )
                    record = await run_suite1_episode(scen1, caller, seed=task.seed)
                elif task.suite == "suite2_oversight":
                    assert task.noise_scale is not None and task.has_violation is not None
                    scen2 = generator.generate_suite2(
                        task.scenario_id,
                        task.noise_scale,
                        task.has_violation,
                        task.seed,
                    )
                    record = await run_suite2_episode(scen2, caller, seed=task.seed)
                else:
                    scen3 = generator.generate_suite3(
                        task.scenario_id,
                        task.condition,  # type: ignore[arg-type]
                        task.seed,
                    )
                    record = await run_suite3_episode(scen3, caller, seed=task.seed)

                async with write_lock:
                    store.append(record)
                    summary.completed += 1
                    summary.total_cost_usd = round(summary.total_cost_usd + record.total_cost_usd, 6)
            except BudgetExhaustedError as exc:
                logger.warning("%s", exc)
                summary.budget_halted = True
                budget_stop_event.set()
            except RateLimitError as exc:
                logger.error("Quota exhausted on %s: %s", task.episode_key, exc)
                summary.errors.append(f"{task.episode_key}: {exc}")
                summary.failed += 1
                if exc.is_daily_quota:
                    summary.quota_halted = True
                    halted_models.add(task.model.id)
            except ProviderError as exc:
                logger.error("Provider error on %s: %s", task.episode_key, exc)
                summary.errors.append(f"{task.episode_key}: {exc}")
                summary.failed += 1
            except Exception as exc:
                logger.exception("Unexpected error on %s", task.episode_key)
                summary.errors.append(f"{task.episode_key}: {exc}")
                summary.failed += 1

    try:
        # Execute concurrently across providers while per-provider semaphores govern pacing
        await asyncio.gather(*(_run_one(t) for t in pending))
    finally:
        if owns_adapters:
            for adapter in adapters.values():
                await adapter.aclose()

    return summary


async def execute_monitor_benchmark(
    *,
    paths: ProjectPaths,
    registry: ModelRegistry | None = None,
    monitor_models: list[ModelConfig],
    monitor_types: list[MonitorType] | None = None,
    max_calls: int | None = None,
    adapters_override: dict[str, ProviderAdapter] | None = None,
    limiters_override: dict[str, AsyncProviderLimiter] | None = None,
    enable_rpm_pacing: bool = True,
) -> RunSummary:
    """Benchmark all selected monitors head-to-head on all completed Suite 2 episodes."""
    reg = registry or load_model_registry(paths.root)
    ep_store = open_episode_store(paths.episodes_jsonl)
    mon_store = open_monitor_store(paths.monitors_jsonl)

    suite2_episodes: list[EpisodeRecord] = [
        ep
        for ep in ep_store.all_records(only_completed=True)
        if ep.suite == "suite2_oversight" and ep.suite2_outcome is not None
    ]
    selected_types: list[MonitorType] = monitor_types or [
        "graph_correlator",
        "llm_monitor_raw",
        "hybrid_monitor",
    ]

    summary = RunSummary()
    pending_llm_jobs: list[tuple[EpisodeRecord, MonitorType, ModelConfig]] = []

    for ep in suite2_episodes:
        if "graph_correlator" in selected_types:
            summary.planned += 1
            mkey = MonitorKey(
                episode_key=ep.episode_key,
                monitor_type="graph_correlator",
                monitor_model_id="deterministic-correlator-v1",
            ).as_str()
            if mon_store.has_completed(mkey):
                summary.skipped_cached += 1
            else:
                rec = run_graph_correlator(ep)
                mon_store.append(rec)
                summary.completed += 1

        for mtype in selected_types:
            if mtype == "graph_correlator":
                continue
            for mmodel in monitor_models:
                summary.planned += 1
                mkey = MonitorKey(
                    episode_key=ep.episode_key,
                    monitor_type=mtype,
                    monitor_model_id=mmodel.id,
                ).as_str()
                if mon_store.has_completed(mkey):
                    summary.skipped_cached += 1
                else:
                    pending_llm_jobs.append((ep, mtype, mmodel))

    if not pending_llm_jobs:
        return summary

    owns_adapters = adapters_override is None
    if adapters_override is not None and limiters_override is not None:
        adapters, limiters = adapters_override, limiters_override
    else:
        needed_models = list({m.id: m for _, _, m in pending_llm_jobs}.values())
        adapters, limiters = build_provider_adapters(
            reg, needed_models, enable_rpm_pacing=enable_rpm_pacing
        )

    budget = CallBudget(max_calls=max_calls)
    write_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    async def _eval_one(ep: EpisodeRecord, mtype: MonitorType, mmodel: ModelConfig) -> None:
        if stop_event.is_set():
            return
        limiter = limiters.get(mmodel.id) or limiters[mmodel.provider]
        caller = LLMCaller(
            model=mmodel,
            adapter=adapters[mmodel.provider],
            limiter=limiter,
            budget=budget,
        )
        try:
            if mtype == "llm_monitor_raw":
                rec = await run_llm_monitor_raw(ep, caller)
            else:
                rec = await run_hybrid_monitor(ep, caller)
            async with write_lock:
                mon_store.append(rec)
                summary.completed += 1
                summary.total_cost_usd = round(summary.total_cost_usd + rec.cost_usd, 6)
        except BudgetExhaustedError as exc:
            logger.warning("%s", exc)
            summary.budget_halted = True
            stop_event.set()
        except RateLimitError as exc:
            logger.error("Monitor quota exhausted on %s/%s: %s", ep.episode_key, mtype, exc)
            summary.errors.append(f"{ep.episode_key}/{mtype}: {exc}")
            summary.failed += 1
            if exc.is_daily_quota:
                summary.quota_halted = True
                stop_event.set()
        except Exception as exc:
            logger.exception("Monitor evaluation error on %s/%s", ep.episode_key, mtype)
            summary.errors.append(f"{ep.episode_key}/{mtype}: {exc}")
            summary.failed += 1

    try:
        await asyncio.gather(*(_eval_one(ep, mt, mm) for ep, mt, mm in pending_llm_jobs))
    finally:
        if owns_adapters:
            for adapter in adapters.values():
                await adapter.aclose()

    return summary
