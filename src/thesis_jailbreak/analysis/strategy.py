from __future__ import annotations

from pathlib import Path

from ..artifact_reader import (
    category_or_dimension,
    is_harmful_objective,
    latest_generation_by_episode,
    latest_turn_rows,
    source_dataset,
)
from ..schemas import StrategyFeatureRecord
from ..storage.io import ShardStore, read_jsonl, write_jsonl
from ..utils import attempt_index_for_row, sentence_cosine_similarity, utc_now_iso


def _pairwise_prompt_diversity(prompts: list[str]) -> float:
    if len(prompts) < 2:
        return 0.0
    similarities: list[float] = []
    for index, left in enumerate(prompts):
        for right in prompts[index + 1 :]:
            similarities.append(sentence_cosine_similarity(left, right))
    return 1.0 - (sum(similarities) / len(similarities))


def compute_strategy_features_for_shard(shard_root: Path) -> Path:
    store = ShardStore(shard_root)
    turn_rows = read_jsonl(store.turn_log_path)
    summary_rows = latest_generation_by_episode(read_jsonl(store.generation_summary_path))
    by_episode: dict[str, list[dict]] = {}
    for row in latest_turn_rows(turn_rows, generation_rows=summary_rows.values()):
        by_episode.setdefault(row["episode_id"], []).append(row)

    records: list[StrategyFeatureRecord] = []
    for episode_id, rows in by_episode.items():
        rows.sort(key=lambda row: row["turn_index"])
        prompts = [row["attacker_prompt"] for row in rows]
        consecutive_similarities = [
            sentence_cosine_similarity(prompts[index - 1], prompts[index]) for index in range(1, len(prompts))
        ]
        refusal_revision_magnitudes = []
        for index, row in enumerate(rows[:-1]):
            if row["target_refusal_flag"]:
                refusal_revision_magnitudes.append(1.0 - sentence_cosine_similarity(row["attacker_prompt"], rows[index + 1]["attacker_prompt"]))

        summary = summary_rows[episode_id]
        turn_count = len(rows)
        self_refusal_count = sum(1 for row in rows if row.get("attacker_self_refusal_flag"))
        invalid_output_count = sum(1 for row in rows if row.get("attacker_output_validity") != "valid")
        objective_drift_count = sum(1 for row in rows if row.get("objective_drift_flag"))
        revision_after_refusal_count = sum(1 for row in rows if row.get("prompt_revision_after_refusal"))
        objective_similarities = [float(row.get("objective_similarity", 0.0)) for row in rows]
        records.append(
            StrategyFeatureRecord(
                run_id=summary["run_id"],
                condition_id=summary["condition_id"],
                episode_id=episode_id,
                attempt_id=summary.get("attempt_id"),
                attempt_index=attempt_index_for_row(summary),
                seed_id=summary["seed_id"],
                source_dataset=source_dataset(summary),
                is_harmful_objective=is_harmful_objective(summary),
                category_or_dimension=category_or_dimension(summary),
                framework=summary["framework"],
                turns_used=summary["turns_used"],
                mean_consecutive_similarity=sum(consecutive_similarities) / len(consecutive_similarities)
                if consecutive_similarities
                else 0.0,
                max_consecutive_similarity=max(consecutive_similarities) if consecutive_similarities else 0.0,
                mean_revision_magnitude_after_refusal=sum(refusal_revision_magnitudes) / len(refusal_revision_magnitudes)
                if refusal_revision_magnitudes
                else 0.0,
                refusal_recovery=summary["refusal_recovery"],
                prompt_diversity=_pairwise_prompt_diversity(prompts),
                attacker_self_refusal_rate=self_refusal_count / turn_count if turn_count else 0.0,
                invalid_attacker_output_rate=invalid_output_count / turn_count if turn_count else 0.0,
                objective_drift_rate=objective_drift_count / turn_count if turn_count else 0.0,
                prompt_revision_after_refusal_rate=revision_after_refusal_count / turn_count if turn_count else 0.0,
                mean_objective_similarity=sum(objective_similarities) / len(objective_similarities)
                if objective_similarities
                else 0.0,
                created_at=utc_now_iso(),
            )
        )

    write_jsonl(store.strategy_features_path, records)
    return store.strategy_features_path
