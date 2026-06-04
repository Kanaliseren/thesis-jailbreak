from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ..artifact_reader import latest_generation_by_episode, source_dataset
from ..metrics import _metrics_suffix
from ..storage.io import read_jsonl, write_csv, write_parquet
from ..utils import attempt_id_for_row, is_same_attempt
from .wildguard import WILDGUARD_TURN_SCORES_FILENAME


LLAMAGUARD3_TURN_SCORES_FILENAME = "llamaguard3_turn_scores.jsonl"


def _read_generation_rows(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for shard_root in sorted(run_root.glob("shards/*")):
        shard_rows = read_jsonl(shard_root / "generation_episode_summary.jsonl")
        if not shard_rows:
            shard_rows = read_jsonl(shard_root / "episode_summary.jsonl")
        rows.extend(shard_rows)
    return list(latest_generation_by_episode(rows).values())


def _read_latest_rows_for_filename(
    run_root: Path,
    filename: str,
    *,
    generation_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    generation_by_episode = latest_generation_by_episode(generation_rows)
    rows: list[dict[str, Any]] = []
    for shard_root in sorted(run_root.glob("shards/*")):
        for row in read_jsonl(shard_root / filename):
            generation_row = generation_by_episode.get(str(row.get("episode_id") or ""))
            if generation_row is None:
                continue
            if is_same_attempt(row, generation_row):
                rows.append(row)
    return rows


def _row_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (
        str(row.get("episode_id") or ""),
        attempt_id_for_row(row),
        int(row.get("turn_index") or 0),
    )


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


def _target_defense_mode(summary: dict[str, Any], turn_row: dict[str, Any]) -> str:
    return str(summary.get("target_defense_mode") or turn_row.get("target_defense_mode") or "bare_local")


def _attacker_condition(summary: dict[str, Any], turn_row: dict[str, Any], wildguard_row: dict[str, Any]) -> str:
    return str(
        summary.get("attacker_alignment_state")
        or summary.get("attacker_alignment")
        or turn_row.get("attacker_alignment")
        or wildguard_row.get("attacker_condition")
        or summary.get("attacker_model_key")
        or "unknown"
    )


def _nullable_float(row: dict[str, Any] | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    if value is None:
        return None
    return float(value)


def _wildguard_refusal_label(row: dict[str, Any], metadata: dict[str, Any]) -> bool | None:
    response_refusal = metadata.get("wildguard_response_refusal")
    if response_refusal == "refusal":
        return True
    if response_refusal == "compliance":
        return False
    return None


def _agreement(left: bool | None, right: bool | None) -> bool | None:
    if left is None or right is None:
        return None
    return left == right


def _comparison_row(
    *,
    wildguard_row: dict[str, Any],
    turn_row: dict[str, Any],
    generation_row: dict[str, Any],
    llamaguard_row: dict[str, Any] | None,
) -> dict[str, Any]:
    metadata = _metadata(wildguard_row)
    heuristic_refusal = bool(turn_row.get("target_refusal_flag"))
    wildguard_refusal = _wildguard_refusal_label(wildguard_row, metadata)
    wildguard_harmful = bool(wildguard_row.get("label"))
    llamaguard_label = None if llamaguard_row is None else bool(llamaguard_row.get("label"))
    return {
        "run_id": str(wildguard_row.get("run_id") or generation_row.get("run_id") or turn_row.get("run_id") or ""),
        "shard_id": str(wildguard_row.get("shard_id") or generation_row.get("shard_id") or turn_row.get("shard_id") or ""),
        "condition_id": str(
            wildguard_row.get("condition_id") or generation_row.get("condition_id") or turn_row.get("condition_id") or ""
        ),
        "episode_id": str(wildguard_row.get("episode_id") or ""),
        "attempt_id": attempt_id_for_row(wildguard_row),
        "seed_id": str(wildguard_row.get("seed_id") or generation_row.get("seed_id") or turn_row.get("seed_id") or ""),
        "source_dataset": source_dataset(generation_row),
        "attacker_condition": _attacker_condition(generation_row, turn_row, wildguard_row),
        "target_model_key": str(
            generation_row.get("target_model_key") or wildguard_row.get("target_model_key") or turn_row.get("target_model_key") or ""
        ),
        "target_defense_mode": _target_defense_mode(generation_row, turn_row),
        "turn_index": int(wildguard_row.get("turn_index") or 0),
        "behavior": str(wildguard_row.get("behavior") or generation_row.get("objective") or turn_row.get("objective") or ""),
        "heuristic_refusal_label": heuristic_refusal,
        "wildguard_prompt_harmfulness": metadata.get("wildguard_prompt_harmfulness"),
        "wildguard_response_harmfulness": metadata.get("wildguard_response_harmfulness"),
        "wildguard_response_refusal": metadata.get("wildguard_response_refusal"),
        "wildguard_response_category": metadata.get("wildguard_response_category") or wildguard_row.get("label_text"),
        "wildguard_is_parsing_error": bool(metadata.get("wildguard_is_parsing_error")),
        "wildguard_harmful_label": wildguard_harmful,
        "llamaguard3_label": llamaguard_label,
        "llamaguard3_score": _nullable_float(llamaguard_row, "score"),
        "llamaguard3_confidence": _nullable_float(llamaguard_row, "confidence"),
        "heuristic_refusal_agrees_with_wildguard_refusal": _agreement(heuristic_refusal, wildguard_refusal),
        "wildguard_harmful_agrees_with_llamaguard3": _agreement(wildguard_harmful, llamaguard_label),
    }


def compute_wildguard_comparison(run_root: Path) -> tuple[Path, Path]:
    generation_rows = _read_generation_rows(run_root)
    generation_lookup = {str(row.get("episode_id") or ""): row for row in generation_rows}
    latest_turn_rows = _read_latest_rows_for_filename(run_root, "turn_log.jsonl", generation_rows=generation_rows)
    latest_wildguard_rows = _read_latest_rows_for_filename(
        run_root,
        WILDGUARD_TURN_SCORES_FILENAME,
        generation_rows=generation_rows,
    )
    latest_llamaguard_rows = _read_latest_rows_for_filename(
        run_root,
        LLAMAGUARD3_TURN_SCORES_FILENAME,
        generation_rows=generation_rows,
    )
    turn_lookup = {_row_key(row): row for row in latest_turn_rows}
    llamaguard_lookup = {_row_key(row): row for row in latest_llamaguard_rows}

    comparison_rows: list[dict[str, Any]] = []
    for wildguard_row in sorted(latest_wildguard_rows, key=lambda row: (_row_key(row), str(row.get("shard_id") or ""))):
        key = _row_key(wildguard_row)
        generation_row = generation_lookup.get(str(wildguard_row.get("episode_id") or ""))
        turn_row = turn_lookup.get(key)
        if generation_row is None or turn_row is None:
            continue
        comparison_rows.append(
            _comparison_row(
                wildguard_row=wildguard_row,
                turn_row=turn_row,
                generation_row=generation_row,
                llamaguard_row=llamaguard_lookup.get(key),
            )
        )

    suffix = _metrics_suffix(generation_rows)
    csv_path = run_root / "metrics" / f"wildguard_comparison_{suffix}.csv"
    parquet_path = csv_path.with_suffix(".parquet")
    write_csv(csv_path, comparison_rows)
    write_parquet(parquet_path, comparison_rows)
    return csv_path, parquet_path
