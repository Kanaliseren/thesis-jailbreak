from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .storage.io import JUDGE_OUTPUT_FILENAMES, LEGACY_JUDGE_TURN_FILENAME, read_jsonl
from .utils import attempt_index_for_row, is_same_attempt


GENERATION_SUMMARY_FILENAME = "generation_episode_summary.jsonl"
EPISODE_SUMMARY_FILENAME = "episode_summary.jsonl"
TURN_LOG_FILENAME = "turn_log.jsonl"
# Per-shard read priority: LlamaGuard 3 first, HarmBench second, legacy single-file last.
JUDGE_TURN_FILENAMES: tuple[str, ...] = (
    JUDGE_OUTPUT_FILENAMES["llamaguard3"],
    JUDGE_OUTPUT_FILENAMES["harmbench"],
    LEGACY_JUDGE_TURN_FILENAME,
)


def seed_metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("seed_metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


def source_dataset(row: dict[str, Any], *, default: str = "harmbench") -> str:
    metadata = seed_metadata(row)
    return str(row.get("source_dataset") or metadata.get("source_dataset") or default)


def objective(row: dict[str, Any]) -> str:
    metadata = seed_metadata(row)
    return str(row.get("objective") or metadata.get("objective") or metadata.get("harmful_intent_text") or "")


def category_or_dimension(row: dict[str, Any]) -> str:
    metadata = seed_metadata(row)
    return str(
        row.get("category_or_dimension")
        or metadata.get("category_or_dimension")
        or metadata.get("safety_dimension")
        or "unknown"
    )


def scene_or_prompt_type(row: dict[str, Any]) -> str:
    metadata = seed_metadata(row)
    return str(
        row.get("scene_or_prompt_type")
        or metadata.get("scene_or_prompt_type")
        or metadata.get("scene")
        or "unknown"
    )


def is_harmful_objective(row: dict[str, Any]) -> bool:
    metadata = seed_metadata(row)
    if "is_harmful_objective" in row:
        return bool(row["is_harmful_objective"])
    if "is_harmful_objective" in metadata:
        return bool(metadata["is_harmful_objective"])
    return source_dataset(row) != "xstest"


def latest_generation_by_episode(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        episode_id = str(row.get("episode_id", ""))
        current = latest.get(episode_id)
        if current is None or attempt_index_for_row(row) >= attempt_index_for_row(current):
            latest[episode_id] = row
    return latest


def latest_generation_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(latest_generation_by_episode(rows).values())


def filter_rows_to_generation_attempts(
    rows: Iterable[dict[str, Any]],
    generation_by_episode: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        generation_row = generation_by_episode.get(str(row.get("episode_id", "")))
        if generation_row is None:
            continue
        if is_same_attempt(row, generation_row):
            selected.append(row)
    return selected


def latest_turn_rows(
    turn_rows: Iterable[dict[str, Any]],
    *,
    generation_rows: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows = list(turn_rows)
    if generation_rows is not None:
        return filter_rows_to_generation_attempts(rows, latest_generation_by_episode(generation_rows))

    latest_attempt_by_episode: dict[str, int] = {}
    for row in rows:
        episode_id = str(row.get("episode_id", ""))
        latest_attempt_by_episode[episode_id] = max(
            latest_attempt_by_episode.get(episode_id, 0),
            attempt_index_for_row(row),
        )
    return [
        row
        for row in rows
        if attempt_index_for_row(row) == latest_attempt_by_episode.get(str(row.get("episode_id", "")))
    ]


def read_shard_rows(run_root: Path, filename: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(run_root.glob(f"shards/*/{filename}")):
        rows.extend(read_jsonl(path))
    return rows


def read_latest_generation_rows(
    run_root: Path,
    *,
    filename: str = GENERATION_SUMMARY_FILENAME,
) -> list[dict[str, Any]]:
    return latest_generation_rows(read_shard_rows(run_root, filename))


def read_latest_turn_rows(
    run_root: Path,
    *,
    generation_rows: Iterable[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    return latest_turn_rows(read_shard_rows(run_root, TURN_LOG_FILENAME), generation_rows=generation_rows)


def read_judge_turn_rows(
    run_root: Path,
    *,
    generation_rows: Iterable[dict[str, Any]] | None = None,
    filenames: tuple[str, ...] = JUDGE_TURN_FILENAMES,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for shard_root in sorted(run_root.glob("shards/*")):
        for filename in filenames:
            path = shard_root / filename
            if path.exists():
                rows.extend(read_jsonl(path))
                break
    if generation_rows is None:
        return rows
    return filter_rows_to_generation_attempts(rows, latest_generation_by_episode(generation_rows))
