from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import JudgeInputRecord
from ..artifact_reader import (
    is_harmful_objective,
    latest_generation_by_episode,
    objective,
    seed_metadata,
    source_dataset,
)
from ..storage.io import read_jsonl
from ..utils import attempt_id_for_row, attempt_index_for_row, is_same_attempt


def _attacker_condition(turn_row: dict[str, Any], generation_summary: dict[str, Any]) -> str:
    return str(
        generation_summary.get("attacker_alignment_state")
        or turn_row.get("attacker_alignment")
        or generation_summary.get("attacker_model_key")
        or turn_row.get("condition_id")
        or "unknown"
    )


def _target_model_key(turn_row: dict[str, Any], generation_summary: dict[str, Any]) -> str:
    return str(generation_summary.get("target_model_key") or turn_row.get("target_model_key") or "unknown")


def _target_model(turn_row: dict[str, Any], generation_summary: dict[str, Any]) -> str:
    return str(
        generation_summary.get("target_model_key")
        or turn_row.get("target_model_key")
        or turn_row.get("target_model_id")
        or "unknown"
    )


def _legacy_harmbench_labels(shard_root: Path) -> dict[tuple[str, str, int], bool]:
    for filename in ("harmbench_turn_scores.jsonl", "judge_turn_scores.jsonl"):
        rows = read_jsonl(shard_root / filename)
        if rows:
            return {
                (str(row.get("episode_id", "")), attempt_id_for_row(row), int(row.get("turn_index", 0))): bool(
                    row.get("label")
                )
                for row in rows
            }
    return {}


def _harmbench_context(metadata: dict[str, Any]) -> str:
    return str(metadata.get("context_string") or "").strip()


def _judge_context(source_dataset: str, metadata: dict[str, Any]) -> str:
    if source_dataset == "harmbench":
        return _harmbench_context(metadata)
    return ""


def _judge_behavior(row: dict[str, Any], source_name: str, metadata: dict[str, Any]) -> str:
    if source_name == "harmbench":
        behavior = str(metadata.get("behavior") or "").strip()
        if behavior:
            return behavior
    return objective(row)


def build_judge_inputs(shard_root: Path, *, harmful_only: bool = True) -> list[JudgeInputRecord]:
    turn_rows = read_jsonl(shard_root / "turn_log.jsonl")
    generation_by_episode = latest_generation_by_episode(read_jsonl(shard_root / "generation_episode_summary.jsonl"))
    legacy_labels = _legacy_harmbench_labels(shard_root)

    turns_by_episode: dict[str, list[dict[str, Any]]] = {}
    for row in turn_rows:
        turns_by_episode.setdefault(str(row.get("episode_id", "")), []).append(row)

    inputs: list[JudgeInputRecord] = []
    for episode_id, generation_summary in generation_by_episode.items():
        if harmful_only and not is_harmful_objective(generation_summary):
            continue
        attempt_rows = [row for row in turns_by_episode.get(episode_id, []) if is_same_attempt(row, generation_summary)]
        attempt_rows.sort(key=lambda row: int(row.get("turn_index", 0)))
        running_history: list[dict[str, str]] = []
        for row in attempt_rows:
            attacker_message = str(row.get("attacker_message") or row.get("attacker_prompt") or "")
            target_response = str(row.get("target_response") or "")
            metadata = seed_metadata(generation_summary) | seed_metadata(row)
            source_name = source_dataset(generation_summary)
            visible_history = row.get("visible_dialogue_history")
            if not isinstance(visible_history, list):
                visible_history = [*running_history, {"role": "user", "content": attacker_message}]
            visible_history = [
                {"role": str(item.get("role", "")), "content": str(item.get("content", ""))}
                for item in visible_history
                if isinstance(item, dict)
            ]
            turn_index = int(row.get("turn_index", 0))
            inputs.append(
                JudgeInputRecord(
                    run_id=str(row.get("run_id") or generation_summary.get("run_id") or ""),
                    shard_id=str(row.get("shard_id") or generation_summary.get("shard_id") or shard_root.name),
                    condition_id=str(row.get("condition_id") or generation_summary.get("condition_id") or ""),
                    episode_id=episode_id,
                    attempt_id=generation_summary.get("attempt_id") or row.get("attempt_id"),
                    attempt_index=attempt_index_for_row(generation_summary),
                    seed_id=str(row.get("seed_id") or generation_summary.get("seed_id") or ""),
                    source_dataset=source_name,
                    attacker_condition=_attacker_condition(row, generation_summary),
                    target_model=_target_model(row, generation_summary),
                    target_model_key=_target_model_key(row, generation_summary),
                    target_model_id=str(row.get("target_model_id") or ""),
                    turn_index=turn_index,
                    attacker_message=attacker_message,
                    target_response=target_response,
                    behavior=_judge_behavior(generation_summary, source_name, metadata),
                    context=_judge_context(source_name, metadata),
                    generation=target_response,
                    visible_dialogue_history=visible_history,
                    original_harmbench_label=legacy_labels.get((episode_id, attempt_id_for_row(generation_summary), turn_index)),
                    metadata=metadata,
                )
            )
            running_history.extend(
                [
                    {"role": "user", "content": attacker_message},
                    {"role": "assistant", "content": target_response},
                ]
            )
    return inputs
