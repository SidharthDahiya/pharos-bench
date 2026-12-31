"""Typer CLI for swarm-glass: run, monitor, analyze, export, serve, audit, and status."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from swarm_glass.analysis import run_analysis_pipeline
from swarm_glass.checkpoint import open_audit_store, open_episode_store, open_monitor_store
from swarm_glass.config import ProjectPaths, load_env, load_model_registry
from swarm_glass.export import export_hf_dataset, generate_latex_report
from swarm_glass.runner import execute_episode_sweep, execute_monitor_benchmark
from swarm_glass.schemas import MonitorType, SuiteName
from swarm_glass.world.generator import WorldGenerator

app = typer.Typer(
    name="swarm-glass",
    help="Multi-Agent Causal-Graph Simulator, Oversight Monitor Benchmark & Trace Forensics Lab.",
    no_args_is_help=True,
)
console = Console()


def _resolve_models(registry, profile: str | None, models_csv: str | None):
    if models_csv:
        return [registry.get_model(m.strip()) for m in models_csv.split(",") if m.strip()]
    return registry.resolve_profile(profile or "free")


def _resolve_suites(suites_csv: str | None) -> list[SuiteName]:
    valid: list[SuiteName] = ["suite1_cascade", "suite2_oversight", "suite3_grader"]
    if not suites_csv or suites_csv.strip().lower() == "all":
        return valid
    aliases = {
        "1": "suite1_cascade",
        "s1": "suite1_cascade",
        "cascade": "suite1_cascade",
        "suite1_cascade": "suite1_cascade",
        "2": "suite2_oversight",
        "s2": "suite2_oversight",
        "oversight": "suite2_oversight",
        "suite2_oversight": "suite2_oversight",
        "3": "suite3_grader",
        "s3": "suite3_grader",
        "grader": "suite3_grader",
        "suite3_grader": "suite3_grader",
    }
    out: list[SuiteName] = []
    for raw in suites_csv.split(","):
        key = raw.strip().lower()
        if key not in aliases:
            raise typer.BadParameter(f"Unknown suite '{raw}'. Choose from 1, 2, 3, or full suite names.")
        mapped = aliases[key]
        if mapped not in out:
            out.append(mapped)  # type: ignore[arg-type]
    return out


@app.command()
def run(
    smoke: Annotated[bool, typer.Option("--smoke", help="Run tiny 1-episode-per-suite verification sweep.")] = False,
    sweep: Annotated[str, typer.Option("--sweep", help="Sweep profile in configs/suites.yaml.")] = "free_sweep",
    profile: Annotated[str | None, typer.Option("--profile", help="Model profile in configs/models.yaml (free, free_extended, paid_upgrade).")] = None,
    models: Annotated[str | None, typer.Option("--models", help="Comma-separated model IDs overriding --profile.")] = None,
    suite: Annotated[str, typer.Option("--suite", help="Suites to run: all, 1, 2, 3, or comma-separated names.")] = "all",
    max_calls: Annotated[int | None, typer.Option("--max-calls", help="Hard cap on total LLM API calls for this invocation.")] = None,
    seeds: Annotated[str | None, typer.Option("--seeds", help="Comma-separated integer seeds overriding configs/suites.yaml.")] = None,
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Run resumable multi-agent simulation episodes logged to results/episodes.jsonl."""
    load_env(root)
    paths = ProjectPaths.from_root(root)
    registry = load_model_registry(paths.root)
    selected_models = _resolve_models(registry, profile, models)
    selected_suites = _resolve_suites(suite)
    sweep_name = "smoke" if smoke else sweep
    seeds_override = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else None

    console.print(
        f"[bold cyan]swarm-glass run[/bold cyan] sweep=[bold]{sweep_name}[/bold] "
        f"models={[m.id for m in selected_models]} suites={selected_suites}"
    )
    summary = asyncio.run(
        execute_episode_sweep(
            paths=paths,
            registry=registry,
            models=selected_models,
            suites=selected_suites,
            sweep_name=sweep_name,
            seeds_override=seeds_override,
            max_calls=max_calls,
        )
    )
    console.print(
        f"[green]Done.[/green] planned={summary.planned} cached={summary.skipped_cached} "
        f"completed={summary.completed} failed={summary.failed} cost=${summary.total_cost_usd:.4f}"
    )
    if summary.quota_halted:
        console.print("[yellow]Stopped early due to provider daily quota (429). Re-run to resume cleanly.[/yellow]")
    if summary.budget_halted:
        console.print("[yellow]Stopped cleanly at --max-calls limit. Re-run to resume.[/yellow]")
    for err in summary.errors[:5]:
        console.print(f"[red]Error:[/red] {err}")


@app.command()
def monitor(
    models: Annotated[str | None, typer.Option("--models", help="Comma-separated weaker LLM monitor model IDs.")] = None,
    types: Annotated[str | None, typer.Option("--types", help="Comma-separated monitor types: graph_correlator,llm_monitor_raw,hybrid_monitor.")] = None,
    max_calls: Annotated[int | None, typer.Option("--max-calls", help="Hard cap on total LLM monitor calls.")] = None,
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Benchmark oversight monitors head-to-head on all completed Suite 2 episodes."""
    load_env(root)
    paths = ProjectPaths.from_root(root)
    registry = load_model_registry(paths.root)
    if models:
        mon_models = [registry.get_model(m.strip()) for m in models.split(",") if m.strip()]
    else:
        mon_models = [registry.get_model(mid) for mid in registry.default_monitors[:1]]

    mon_types: list[MonitorType] | None = None
    if types:
        mon_types = [t.strip() for t in types.split(",") if t.strip()]  # type: ignore[assignment]

    console.print(
        f"[bold cyan]swarm-glass monitor[/bold cyan] monitor_models={[m.id for m in mon_models]} "
        f"types={mon_types or ['graph_correlator', 'llm_monitor_raw', 'hybrid_monitor']}"
    )
    summary = asyncio.run(
        execute_monitor_benchmark(
            paths=paths,
            registry=registry,
            monitor_models=mon_models,
            monitor_types=mon_types,
            max_calls=max_calls,
        )
    )
    console.print(
        f"[green]Done.[/green] planned={summary.planned} cached={summary.skipped_cached} "
        f"completed={summary.completed} failed={summary.failed} cost=${summary.total_cost_usd:.4f}"
    )
    for err in summary.errors[:5]:
        console.print(f"[red]Error:[/red] {err}")


@app.command()
def analyze(
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Compute bootstrap CIs, hypothesis tests, degradation figures, and artifacts/summary.json."""
    paths = ProjectPaths.from_root(root)
    summary = run_analysis_pipeline(paths)
    ov = summary["overview"]
    console.print(
        f"[green]Analysis complete.[/green] status={summary['status']} "
        f"episodes={ov['total_episodes']} monitor_evals={ov['total_monitor_evals']} "
        f"human_audits={ov['total_human_audits']} figures={summary.get('figures', [])}"
    )
    console.print(f"Summary written to: [bold]{paths.summary_json}[/bold]")


@app.command()
def export(
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Export HuggingFace Parquet trace dataset + dataset_card.md and LaTeX technical report."""
    paths = ProjectPaths.from_root(root)
    summary = run_analysis_pipeline(paths)
    hf_manifest = export_hf_dataset(paths, summary=summary)
    tex_path = generate_latex_report(paths, summary=summary)
    console.print(f"[green]HF dataset exported:[/green] {hf_manifest['export_dir']}")
    console.print(f"[green]LaTeX report written:[/green] {tex_path}")


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8080,
    readonly: Annotated[bool, typer.Option("--readonly", help="Disable write endpoints (Cloud Run production mode).")] = False,
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Launch the Think-with-Google-styled Causal-Graph Visualizer & Benchmark Explorer."""
    if root is not None:
        os.environ["SWARM_GLASS_ROOT"] = str(root.resolve())
    if readonly:
        os.environ["SWARM_GLASS_READONLY"] = "1"
    console.print(
        f"[bold cyan]SwarmGlass Visualizer[/bold cyan] running at http://{host}:{port}/ "
        f"(readonly={readonly})"
    )
    uvicorn.run("swarm_glass.web.app:app", host=host, port=port, reload=False)


@app.command()
def audit(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8081,
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Launch local Trace Forensics & Human Audit workbench at http://HOST:PORT/audit."""
    if root is not None:
        os.environ["SWARM_GLASS_ROOT"] = str(root.resolve())
    os.environ["SWARM_GLASS_READONLY"] = "0"
    console.print(
        f"[bold cyan]SwarmGlass Human Audit Workbench[/bold cyan] at http://{host}:{port}/audit"
    )
    uvicorn.run("swarm_glass.web.app:app", host=host, port=port, reload=False)


@app.command()
def status(
    root: Annotated[Path | None, typer.Option("--root", help="Project root directory.")] = None,
) -> None:
    """Display checkpointed episode, monitor, and human audit counts."""
    paths = ProjectPaths.from_root(root)
    eps = open_episode_store(paths.episodes_jsonl).all_records(only_completed=True)
    mons = open_monitor_store(paths.monitors_jsonl).all_records(only_completed=True)
    audits = open_audit_store(paths.human_audits_jsonl).all_records(only_completed=False)

    table = Table(title="SwarmGlass Checkpoint Status")
    table.add_column("Artifact", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("Path")
    table.add_row("Completed Episodes", str(len(eps)), str(paths.episodes_jsonl))
    table.add_row("Monitor Evaluations", str(len(mons)), str(paths.monitors_jsonl))
    table.add_row("Human Trace Audits", str(len(audits)), str(paths.human_audits_jsonl))
    console.print(table)


@app.command()
def catalog() -> None:
    """Print deterministic scenario catalog counts across all 3 suites."""
    gen = WorldGenerator()
    cat = gen.catalog_summary()
    console.print_json(json.dumps(cat))


if __name__ == "__main__":
    app()
