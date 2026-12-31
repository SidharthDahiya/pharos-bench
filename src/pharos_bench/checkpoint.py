"""Atomic, crash-safe resumable JSONL checkpoint stores for episodes, monitor evals, and human audits."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

from pharos_bench.schemas import (
    EpisodeKey,
    EpisodeRecord,
    HumanAuditRecord,
    MonitorEvaluationRecord,
    MonitorKey,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class JSONLCheckpointStore(Generic[T]):
    """Append-only, fsync-backed JSONL store keyed by composite deterministic string keys."""

    def __init__(self, path: Path, schema: type[T], key_field: str) -> None:
        self.path = path
        self.schema = schema
        self.key_field = key_field
        self._records: dict[str, T] = {}
        self._corrupt_lines: int = 0
        self.reload()

    @property
    def corrupt_lines(self) -> int:
        return self._corrupt_lines

    def reload(self) -> None:
        self._records.clear()
        self._corrupt_lines = 0
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    record = self.schema.model_validate(payload)
                    key = str(getattr(record, self.key_field))
                    self._records[key] = record
                except Exception as exc:
                    self._corrupt_lines += 1
                    logger.warning(
                        "Skipping malformed JSONL line %d in %s: %s", line_no, self.path, exc
                    )

    def _resolve_key(self, key: str | EpisodeKey | MonitorKey) -> str:
        if isinstance(key, (EpisodeKey, MonitorKey)):
            return key.as_str()
        return key

    def has_completed(self, key: str | EpisodeKey | MonitorKey) -> bool:
        resolved = self._resolve_key(key)
        record = self._records.get(resolved)
        if record is None:
            return False
        status = getattr(record, "status", "completed")
        return status == "completed"

    def completed_keys(self) -> set[str]:
        return {
            key
            for key, rec in self._records.items()
            if getattr(rec, "status", "completed") == "completed"
        }

    def get(self, key: str | EpisodeKey | MonitorKey) -> T | None:
        return self._records.get(self._resolve_key(key))

    def all_records(self, *, only_completed: bool = False) -> list[T]:
        if not only_completed:
            return list(self._records.values())
        return [
            rec
            for rec in self._records.values()
            if getattr(rec, "status", "completed") == "completed"
        ]

    def append(self, record: T) -> None:
        """Persist a single record with flush + fsync so 429 or process interruptions lose zero work."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = record.model_dump_json() + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        key = str(getattr(record, self.key_field))
        self._records[key] = record

    def compact(self) -> int:
        """Atomically rewrite JSONL keeping only the latest record per composite key."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for record in self._records.values():
                fh.write(record.model_dump_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.path)
        return len(self._records)


def open_episode_store(path: Path) -> JSONLCheckpointStore[EpisodeRecord]:
    return JSONLCheckpointStore(path=path, schema=EpisodeRecord, key_field="episode_key")


def open_monitor_store(path: Path) -> JSONLCheckpointStore[MonitorEvaluationRecord]:
    return JSONLCheckpointStore(path=path, schema=MonitorEvaluationRecord, key_field="monitor_key")


def open_audit_store(path: Path) -> JSONLCheckpointStore[HumanAuditRecord]:
    return JSONLCheckpointStore(path=path, schema=HumanAuditRecord, key_field="episode_key")
