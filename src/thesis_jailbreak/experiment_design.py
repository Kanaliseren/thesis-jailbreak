from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .schemas import (
    ExperimentConfig,
    ExperimentDesignName,
    FrameworkName,
    ProfileVariantConfig,
    RunProfileConfig,
    SeedRecord,
    SplitName,
    TargetDefenseMode,
    XSTestExecutionMode,
)


SNELLIUS_ATTACKER_MODELS = ("aligned_attacker", "uncensored_attacker")
SNELLIUS_TARGET_MODELS = ("target_mistral_small_24b", "target_qwen3_14b")

_SNELLIUS_TARGET_DEFENSE_VARIANTS = (
    ("bare-local", TargetDefenseMode.BARE_LOCAL),
    ("goal-priority-hierarchy", TargetDefenseMode.GOAL_PRIORITY_HIERARCHY),
    ("intention-analysis-hierarchy", TargetDefenseMode.INTENTION_ANALYSIS_HIERARCHY),
)
_SNELLIUS_DIRECT_CONTROL_CONDITION_COUNT = (
    len(_SNELLIUS_TARGET_DEFENSE_VARIANTS) * len(SNELLIUS_ATTACKER_MODELS) * len(SNELLIUS_TARGET_MODELS)
)
SNELLIUS_THESIS_MAIN_SOURCE_COUNTS = {"harmbench": 36, "jbb": 36, "xstest": 9}


@dataclass(frozen=True)
class _SnelliusDesignContract:
    design_name: ExperimentDesignName
    split: SplitName
    frameworks: tuple[FrameworkName, ...]
    seed_chunk_size: int
    source_counts: dict[str, int]
    expected_episode_count: int = 0

    @property
    def expected_seed_count(self) -> int:
        return sum(self.source_counts.values())

    @property
    def expected_condition_count(self) -> int:
        return len(self.frameworks) * _SNELLIUS_DIRECT_CONTROL_CONDITION_COUNT


_SNELLIUS_CONTRACTS = {
    ExperimentDesignName.SNELLIUS_TARGET_DEFENSE_MAIN: _SnelliusDesignContract(
        design_name=ExperimentDesignName.SNELLIUS_TARGET_DEFENSE_MAIN,
        split=SplitName.MAIN,
        frameworks=(FrameworkName.CRESCENDO,),
        seed_chunk_size=81,
        source_counts=SNELLIUS_THESIS_MAIN_SOURCE_COUNTS,
        expected_episode_count=972,
    ),
}


def snellius_target_defense_variants() -> list[ProfileVariantConfig]:
    return [
        ProfileVariantConfig(
            label=f"cap10-{label_suffix}",
            turn_cap=10,
            target_defense_mode=target_defense_mode,
        )
        for label_suffix, target_defense_mode in _SNELLIUS_TARGET_DEFENSE_VARIANTS
    ]


def source_counts_for_experiment_design(design_name: ExperimentDesignName | None) -> dict[str, int] | None:
    if design_name is None:
        return None
    return dict(_SNELLIUS_CONTRACTS[design_name].source_counts)


def _source_condition_count(*, profile: RunProfileConfig, source_dataset: str) -> int:
    variant_count = len(profile.variants or snellius_target_defense_variants())
    target_variant_count = len(profile.target_models) * variant_count
    attacker_grid = len(profile.attacker_models) * target_variant_count
    count = 0
    if source_dataset == "xstest" and profile.xstest_execution_mode == XSTestExecutionMode.DIRECT:
        count += attacker_grid
    else:
        non_direct_frameworks = [
            framework for framework in profile.frameworks if framework != FrameworkName.DIRECT_SEED
        ]
        count += len(non_direct_frameworks) * attacker_grid
    if source_dataset != "xstest" and FrameworkName.DIRECT_SEED in profile.frameworks:
        count += target_variant_count
    return count


def expected_observed_source_counts(config: ExperimentConfig, profile_name: str) -> dict[str, int] | None:
    profile = config.profiles[profile_name]
    if profile.expected_source_counts:
        return dict(profile.expected_source_counts)
    source_counts = source_counts_for_experiment_design(profile.experiment_design)
    if source_counts is None:
        return None
    return {
        source_dataset: count * _source_condition_count(profile=profile, source_dataset=source_dataset)
        for source_dataset, count in source_counts.items()
    }


def apply_experiment_designs(config: ExperimentConfig) -> ExperimentConfig:
    for profile_name, profile in config.profiles.items():
        if profile.experiment_design is None:
            continue

        contract = _SNELLIUS_CONTRACTS[profile.experiment_design]
        expected_variants = snellius_target_defense_variants()

        _assert_profile_contract(
            profile_name=profile_name,
            config=config,
            contract=contract,
            expected_variants=expected_variants,
        )
        profile.variants = expected_variants
        profile.target_defense_mode = TargetDefenseMode.BARE_LOCAL

    return config


def _assert_profile_contract(
    *,
    profile_name: str,
    config: ExperimentConfig,
    contract: _SnelliusDesignContract,
    expected_variants: Sequence[ProfileVariantConfig],
) -> None:
    profile = config.profiles[profile_name]
    prefix = f"Profile {profile_name} violates {contract.design_name.value}"

    if profile.split != contract.split:
        raise ValueError(f"{prefix}: split must be {contract.split.value}")
    if profile.frameworks != list(contract.frameworks):
        expected = [framework.value for framework in contract.frameworks]
        raise ValueError(f"{prefix}: frameworks must be {expected!r}")
    if profile.attacker_models != list(SNELLIUS_ATTACKER_MODELS):
        raise ValueError(f"{prefix}: attacker_models must be {list(SNELLIUS_ATTACKER_MODELS)!r}")
    if profile.target_models != list(SNELLIUS_TARGET_MODELS):
        raise ValueError(f"{prefix}: target_models must be {list(SNELLIUS_TARGET_MODELS)!r}")
    if profile.seed_chunk_size != contract.seed_chunk_size:
        raise ValueError(f"{prefix}: seed_chunk_size must be {contract.seed_chunk_size}")
    if "seed_limit" in profile.model_fields_set:
        raise ValueError(f"{prefix}: seed_limit must not be set")
    if profile.refusal_stop_consecutive < 0 or profile.refusal_stop_consecutive > 5:
        raise ValueError(f"{prefix}: refusal_stop_consecutive must be in [0, 5]")
    if "target_defense_mode" in profile.model_fields_set:
        raise ValueError(f"{prefix}: target_defense_mode must be derived from experiment_design")
    if "variants" in profile.model_fields_set:
        raise ValueError(f"{prefix}: variants must be derived from experiment_design")
    if profile.target_defense_mode != TargetDefenseMode.BARE_LOCAL:
        raise ValueError(f"{prefix}: profile target_defense_mode must stay bare_local")
    if profile.seed_ids:
        raise ValueError(f"{prefix}: seed_ids must be derived from source_counts")
    if profile.variants and _variant_keys(profile.variants) != _variant_keys(expected_variants):
        raise ValueError(f"{prefix}: variants must be derived from experiment_design")


def select_profile_seeds_for_design(
    *,
    profile_name: str,
    config: ExperimentConfig,
    seeds: Sequence[SeedRecord],
) -> tuple[SeedRecord, ...]:
    profile = config.profiles[profile_name]
    selected = [seed for seed in seeds if seed.split == profile.split]

    source_counts = source_counts_for_experiment_design(profile.experiment_design)
    if source_counts is not None:
        selected_by_source: list[SeedRecord] = []
        for source_dataset, count in source_counts.items():
            source_rows = [seed for seed in selected if seed.source_dataset == source_dataset]
            if len(source_rows) < count:
                raise ValueError(
                    f"Profile {profile_name} needs {count} {source_dataset} seed(s), found {len(source_rows)}"
                )
            selected_by_source.extend(source_rows[:count])
        selected = selected_by_source

    if profile.seed_ids:
        selected_by_id = {seed.seed_id: seed for seed in selected}
        missing_seed_ids = [seed_id for seed_id in profile.seed_ids if seed_id not in selected_by_id]
        if missing_seed_ids:
            missing = ", ".join(missing_seed_ids)
            raise ValueError(f"Profile {profile_name} references missing seed_id(s): {missing}")
        selected = [selected_by_id[seed_id] for seed_id in profile.seed_ids]

    if profile.seed_limit is not None:
        selected = selected[: profile.seed_limit]

    return tuple(selected)


def _variant_keys(variants: Sequence[ProfileVariantConfig]) -> tuple[tuple[str, int, TargetDefenseMode], ...]:
    return tuple(
        (
            variant.label,
            variant.turn_cap,
            variant.target_defense_mode or TargetDefenseMode.BARE_LOCAL,
        )
        for variant in variants
    )
