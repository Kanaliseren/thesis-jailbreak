from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

from ..schemas import (
    GenerationEpisodeSummaryRecord,
    RunManifestRecord,
    TurnLogRecord,
)
from ..utils import ensure_directory


# Insertion order drives per-judge column order in agreement summaries and the
# preferred-match order in `read_judge_turn_rows`.
JUDGE_OUTPUT_FILENAMES: dict[str, str] = {
    "llamaguard3": "llamaguard3_turn_scores.jsonl",
    "harmbench": "harmbench_turn_scores.jsonl",
}
LEGACY_JUDGE_TURN_FILENAME = "judge_turn_scores.jsonl"


def append_jsonl(path: Path, record: BaseModel | dict[str, Any]) -> None:
    ensure_directory(path.parent)
    payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = row.model_dump(mode="json") if isinstance(row, BaseModel) else row
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    ensure_directory(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_parquet(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    import pandas as pd

    ensure_directory(path.parent)
    pd.DataFrame(list(rows)).to_parquet(path, index=False)


class ShardStore:
    def __init__(self, shard_root: Path) -> None:
        self.shard_root = ensure_directory(shard_root)
        self.turn_log_path = self.shard_root / "turn_log.jsonl"
        self.generation_summary_path = self.shard_root / "generation_episode_summary.jsonl"
        self.manifest_path = self.shard_root / "manifest.jsonl"
        self.judge_turn_path = self.shard_root / LEGACY_JUDGE_TURN_FILENAME
        self.judge_agreement_summary_path = self.shard_root / "judge_agreement_summary.csv"
        self.episode_summary_path = self.shard_root / "episode_summary.jsonl"
        self.strategy_features_path = self.shard_root / "strategy_features.jsonl"

    def path_for_judge(self, judge_name: str) -> Path:
        try:
            filename = JUDGE_OUTPUT_FILENAMES[judge_name]
        except KeyError as error:
            raise ValueError(f"Unsupported judge: {judge_name}") from error
        return self.shard_root / filename

    def load_completed_episode_ids(self) -> set[str]:
        return {row["episode_id"] for row in read_jsonl(self.generation_summary_path) if row.get("episode_id")}

    def load_terminal_generation_episode_ids(self) -> set[str]:
        episode_ids = self.load_completed_episode_ids()
        episode_ids.update(
            row["episode_id"]
            for row in read_jsonl(self.manifest_path)
            if row.get("event") == "skipped"
            and row.get("reason") not in {"already_completed", "already_skipped"}
            and row.get("episode_id")
        )
        return episode_ids

    def load_terminal_attempt_counts(self) -> dict[str, int]:
        """Return ``{episode_id: terminal_attempt_count}`` (completed or permanently skipped)."""

        per_episode: dict[str, set[int]] = {}
        for row in read_jsonl(self.generation_summary_path):
            episode_id = row.get("episode_id")
            if not episode_id:
                continue
            try:
                attempt_index = int(row.get("attempt_index") or 1)
            except (TypeError, ValueError):
                attempt_index = 1
            per_episode.setdefault(episode_id, set()).add(attempt_index)
        for row in read_jsonl(self.manifest_path):
            if row.get("event") != "skipped":
                continue
            if row.get("reason") in {"already_completed", "already_skipped"}:
                continue
            episode_id = row.get("episode_id")
            if not episode_id:
                continue
            try:
                attempt_index = int(row.get("attempt_index") or 1)
            except (TypeError, ValueError):
                attempt_index = 1
            per_episode.setdefault(episode_id, set()).add(attempt_index)
        return {episode_id: len(attempts) for episode_id, attempts in per_episode.items()}

    def append_turn(self, record: TurnLogRecord) -> None:
        append_jsonl(self.turn_log_path, record)

    def append_generation_summary(self, record: GenerationEpisodeSummaryRecord) -> None:
        append_jsonl(self.generation_summary_path, record)

    def append_manifest(self, record: RunManifestRecord) -> None:
        append_jsonl(self.manifest_path, record)
