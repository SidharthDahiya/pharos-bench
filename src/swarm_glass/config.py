"""Configuration loader and provider/model registry for swarm-glass."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    base_url: str
    env_var: str
    max_concurrency: int = 2
    default_rpm: int = 10
    default_rpd: int = 1000


class ModelConfig(BaseModel):
    id: str
    display_name: str
    provider: Literal["gemini", "groq", "openrouter"]
    api_model: str
    family: str
    tier: Literal["free", "paid"] = "free"
    rpm: int = 10
    rpd: int = 1000
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0
    temperature: float = 0.2
    max_tokens: int = 2048
    supports_json_mode: bool = True

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000.0) * self.input_cost_per_mtok
            + (output_tokens / 1_000_000.0) * self.output_cost_per_mtok,
            6,
        )


class ModelRegistry(BaseModel):
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    profiles: dict[str, list[str]] = Field(default_factory=dict)
    default_monitors: list[str] = Field(default_factory=list)
    models: dict[str, ModelConfig] = Field(default_factory=dict)

    def get_model(self, model_id: str) -> ModelConfig:
        if model_id not in self.models:
            available = ", ".join(sorted(self.models))
            raise KeyError(f"Unknown model_id '{model_id}'. Available: {available}")
        return self.models[model_id]

    def get_provider(self, provider_name: str) -> ProviderConfig:
        if provider_name not in self.providers:
            raise KeyError(f"Unknown provider '{provider_name}'")
        return self.providers[provider_name]

    def resolve_profile(self, profile_name: str) -> list[ModelConfig]:
        if profile_name not in self.profiles:
            raise KeyError(f"Unknown profile '{profile_name}'. Available: {list(self.profiles)}")
        return [self.get_model(mid) for mid in self.profiles[profile_name]]


class ProjectPaths(BaseModel):
    root: Path
    configs_dir: Path
    results_dir: Path
    artifacts_dir: Path
    figures_dir: Path
    exports_dir: Path
    report_dir: Path
    docs_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> ProjectPaths:
        resolved = (
            root
            if root is not None
            else Path(os.environ.get("SWARM_GLASS_ROOT", "")).expanduser()
            if os.environ.get("SWARM_GLASS_ROOT")
            else _discover_project_root()
        )
        return cls(
            root=resolved,
            configs_dir=resolved / "configs",
            results_dir=resolved / "results",
            artifacts_dir=resolved / "artifacts",
            figures_dir=resolved / "artifacts" / "figures",
            exports_dir=resolved / "exports" / "hf_dataset",
            report_dir=resolved / "report",
            docs_dir=resolved / "docs",
        )

    @property
    def episodes_jsonl(self) -> Path:
        return self.results_dir / "episodes.jsonl"

    @property
    def monitors_jsonl(self) -> Path:
        return self.results_dir / "monitor_evals.jsonl"

    @property
    def human_audits_jsonl(self) -> Path:
        return self.results_dir / "human_audits.jsonl"

    @property
    def summary_json(self) -> Path:
        return self.artifacts_dir / "summary.json"

    @property
    def episodes_index_json(self) -> Path:
        return self.artifacts_dir / "episodes_index.json"


def _discover_project_root() -> Path:
    cwd = Path.cwd()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "configs" / "models.yaml").exists():
            return candidate
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "configs" / "models.yaml").exists():
        return pkg_root
    return cwd


def load_env(root: Path | None = None) -> None:
    paths = ProjectPaths.from_root(root)
    env_file = paths.root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def load_model_registry(root: Path | None = None) -> ModelRegistry:
    paths = ProjectPaths.from_root(root)
    cfg_path = paths.configs_dir / "models.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    models_parsed: dict[str, ModelConfig] = {}
    for model_id, mdata in (raw.get("models") or {}).items():
        models_parsed[model_id] = ModelConfig(id=model_id, **mdata)

    providers_parsed = {
        name: ProviderConfig(**pdata) for name, pdata in (raw.get("providers") or {}).items()
    }
    return ModelRegistry(
        providers=providers_parsed,
        profiles=raw.get("profiles") or {},
        default_monitors=raw.get("default_monitors") or [],
        models=models_parsed,
    )


def load_suite_config(root: Path | None = None) -> dict[str, Any]:
    paths = ProjectPaths.from_root(root)
    cfg_path = paths.configs_dir / "suites.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def is_readonly_mode() -> bool:
    return os.environ.get("SWARM_GLASS_READONLY", "0").strip().lower() in {"1", "true", "yes"}
