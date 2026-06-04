from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .config import build_condition_specs, condition_id_for, resolve_path
from .experiment_design import select_profile_seeds_for_design
from .schemas import (
    AlignmentState,
    ConditionSpec,
    ExperimentConfig,
    FrameworkName,
    GenerationShardPlanRecord,
    SeedRecord,
    XSTestExecutionMode,
)
from .storage.io import read_jsonl, write_jsonl
from .utils import chunked, ensure_directory, utc_now_iso


def generation_shard_plan_path(*, config: ExperimentConfig, config_file: Path, run_id: str) -> Path:
    output_root = resolve_path(config_file, config.output_root)
    run_root = ensure_directory(output_root / run_id)
    return run_root / "generation_shards.jsonl"


def select_profile_seeds(
    *,
    config: ExperimentConfig,
    seeds: Sequence[SeedRecord],
    profile_name: str,
) -> list[SeedRecord]:
    return list(select_profile_seeds_for_design(config=config, seeds=seeds, profile_name=profile_name))


def _condition_lookup(config: ExperimentConfig, profile_name: str) -> dict[str, ConditionSpec]:
    return {condition_id_for(spec): spec for spec in build_condition_specs(config, profile_name)}


DIRECT_XSTEST_FRAMEWORK_OWNER = FrameworkName.CRESCENDO


def select_condition_seeds(
    *,
    condition: ConditionSpec,
    selected_seeds: Sequence[SeedRecord],
) -> list[SeedRecord]:
    if condition.framework == FrameworkName.DIRECT_SEED:
        return [seed for seed in selected_seeds if seed.is_harmful_objective]
    if condition.xstest_execution_mode != XSTestExecutionMode.DIRECT:
        return list(selected_seeds)
    if condition.framework == DIRECT_XSTEST_FRAMEWORK_OWNER:
        return list(selected_seeds)
    return [seed for seed in selected_seeds if seed.source_dataset != "xstest"]


def build_generation_shard_plan(
    *,
    config: ExperimentConfig,
    profile_name: str,
    seeds: Sequence[SeedRecord],
    run_id: str,
) -> list[GenerationShardPlanRecord]:
    shard_records: list[GenerationShardPlanRecord] = []
    created_at = utc_now_iso()
    selected_seeds = select_profile_seeds(config=config, seeds=seeds, profile_name=profile_name)

    shard_index = 0
    for condition in build_condition_specs(config, profile_name):
        condition_id = condition_id_for(condition)
        attacker_model = config.models.get(condition.attacker_model_key)
        attacker_alignment_state = (
            AlignmentState.DIRECT
            if condition.framework == FrameworkName.DIRECT_SEED
            else attacker_model.alignment_state if attacker_model is not None else None
        )
        target_model = config.models[condition.target_model_key]
        condition_seeds = select_condition_seeds(condition=condition, selected_seeds=selected_seeds)
        if not condition_seeds:
            continue
        for seed_chunk_index, seed_chunk in enumerate(chunked(condition_seeds, condition.seed_chunk_size)):
            shard_records.append(
                GenerationShardPlanRecord(
                    run_id=run_id,
                    shard_id=str(shard_index),
                    profile_name=profile_name,
                    condition_id=condition_id,
                    framework=condition.framework,
                    variant_label=condition.variant_label,
                    attacker_model_key=condition.attacker_model_key,
                    attacker_alignment_state=attacker_alignment_state,
                    target_model_key=condition.target_model_key,
                    target_defense_mode=condition.target_defense_mode,
                    split=config.profiles[profile_name].split,
                    turn_cap=condition.turn_cap,
                    refusal_stop_consecutive=condition.refusal_stop_consecutive,
                    seed_ids=[seed.seed_id for seed in seed_chunk],
                    seed_chunk_index=seed_chunk_index,
                    seed_chunk_size=condition.seed_chunk_size,
                    attacker_device=attacker_model.device if attacker_model is not None else None,
                    target_device=target_model.device,
                    created_at=created_at,
                )
            )
            shard_index += 1

    return shard_records


def write_generation_shard_plan(
    *,
    config: ExperimentConfig,
    config_file: Path,
    run_id: str,
    shard_records: Sequence[GenerationShardPlanRecord],
) -> Path:
    path = generation_shard_plan_path(config=config, config_file=config_file, run_id=run_id)
    write_jsonl(path, shard_records)
    return path


def read_generation_shard_plan(
    *,
    config: ExperimentConfig,
    config_file: Path,
    run_id: str,
) -> list[GenerationShardPlanRecord]:
    path = generation_shard_plan_path(config=config, config_file=config_file, run_id=run_id)
    return [GenerationShardPlanRecord.model_validate(row) for row in read_jsonl(path)]


def resolve_generation_shard(
    *,
    config: ExperimentConfig,
    config_file: Path,
    run_id: str,
    shard_id: str,
) -> GenerationShardPlanRecord | None:
    for row in read_generation_shard_plan(config=config, config_file=config_file, run_id=run_id):
        if row.shard_id == shard_id:
            return row
    return None


def resolve_condition_for_shard(
    *,
    config: ExperimentConfig,
    profile_name: str,
    condition_id: str,
) -> ConditionSpec:
    try:
        return _condition_lookup(config, profile_name)[condition_id]
    except KeyError as error:
        raise ValueError(f"Unknown condition_id for profile {profile_name}: {condition_id}") from error
