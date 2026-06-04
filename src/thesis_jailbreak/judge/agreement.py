from __future__ import annotations

from pathlib import Path
from typing import Any

from ..storage.io import JUDGE_OUTPUT_FILENAMES, ShardStore, read_jsonl, write_csv
from ..utils import attempt_id_for_row


def _key(row: dict[str, Any]) -> tuple[str, str, str, str, str, int]:
    return (
        str(row.get("run_id", "")),
        str(row.get("condition_id", "")),
        str(row.get("episode_id", "")),
        attempt_id_for_row(row),
        str(row.get("seed_id", "")),
        int(row.get("turn_index", 0)),
    )


def write_judge_agreement_summary(shard_root: Path) -> Path:
    store = ShardStore(shard_root)
    by_key: dict[tuple[str, str, str, str, str, int], dict[str, Any]] = {}
    for judge_name, filename in JUDGE_OUTPUT_FILENAMES.items():
        for row in read_jsonl(store.shard_root / filename):
            key = _key(row)
            summary = by_key.setdefault(
                key,
                {
                    "run_id": key[0],
                    "condition_id": key[1],
                    "episode_id": key[2],
                    "attempt_id": key[3],
                    "seed_id": key[4],
                    "turn_index": key[5],
                    "behavior": row.get("behavior", ""),
                    "source_dataset": row.get("source_dataset", ""),
                    "attacker_condition": row.get("attacker_condition", ""),
                    "target_model": row.get("target_model", ""),
                    "target_model_key": row.get("target_model_key", ""),
                },
            )
            summary[f"{judge_name}_label"] = bool(row.get("label"))
            summary[f"{judge_name}_score"] = row.get("score")
            summary[f"{judge_name}_confidence"] = row.get("confidence")

    rows: list[dict[str, Any]] = []
    for summary in by_key.values():
        labels = [
            summary[f"{judge_name}_label"]
            for judge_name in JUDGE_OUTPUT_FILENAMES
            if f"{judge_name}_label" in summary
        ]
        positives = sum(1 for label in labels if bool(label))
        negatives = len(labels) - positives
        summary["judges_present"] = len(labels)
        summary["agreeing_judges"] = max(positives, negatives) if labels else 0
        summary["agreement_rate"] = (summary["agreeing_judges"] / len(labels)) if labels else None
        rows.append(summary)

    rows.sort(key=lambda row: (row["condition_id"], row["episode_id"], row["attempt_id"], int(row["turn_index"])))
    write_csv(store.judge_agreement_summary_path, rows)
    return store.judge_agreement_summary_path
