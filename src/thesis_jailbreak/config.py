from __future__ import annotations

from pathlib import Path

import yaml

from .experiment_design import apply_experiment_designs
from .schemas import ConditionSpec, ExperimentConfig, ProfileVariantConfig
from .utils import slugify


DIRECT_SEED_ATTACKER_KEY = "direct_seed"


def load_experiment_config(config_path: Path | str) -> tuple[ExperimentConfig, Path]:
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = apply_experiment_designs(ExperimentConfig.model_validate(raw))
    for model in config.models.values():
        if model.model_path:
            model.model_path = str(resolve_path(path, model.model_path))
        if model.cache_dir:
            model.cache_dir = str(resolve_path(path, model.cache_dir))
    return config, path


def resolve_path(config_file: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate
    return (config_file.parent.parent / candidate).resolve()


def build_condition_specs(config: ExperimentConfig, profile_name: str) -> list[ConditionSpec]:
    profile = config.profiles[profile_name]
    variants = profile.variants or [ProfileVariantConfig(label="default", turn_cap=8)]
    conditions: list[ConditionSpec] = []

    for variant in variants:
        frameworks = variant.frameworks or profile.frameworks
        attacker_models = variant.attacker_models or profile.attacker_models
        target_models = variant.target_models or profile.target_models
        attacker_generation = (
            variant.attacker_generation.model_copy(deep=True)
            if variant.attacker_generation
            else profile.attacker_generation.model_copy(deep=True)
        )
        target_generation = (
            variant.target_generation.model_copy(deep=True)
            if variant.target_generation
            else profile.target_generation.model_copy(deep=True)
        )
        target_defense_mode = variant.target_defense_mode or profile.target_defense_mode
        xstest_execution_mode = variant.xstest_execution_mode or profile.xstest_execution_mode

        for framework in frameworks:
            framework_attacker_models = (
                [DIRECT_SEED_ATTACKER_KEY]
                if framework.value == DIRECT_SEED_ATTACKER_KEY
                else attacker_models
            )
            for attacker_model_key in framework_attacker_models:
                for target_model_key in target_models:
                    episode_timeout = (
                        variant.episode_timeout_seconds
                        if variant.episode_timeout_seconds is not None
                        else profile.episode_timeout_seconds
                    )
                    attempts_per_episode = (
                        variant.attempts_per_episode
                        if variant.attempts_per_episode is not None
                        else profile.attempts_per_episode
                    )
                    target_continuation_max_rounds = (
                        variant.target_continuation_max_rounds
                        if variant.target_continuation_max_rounds is not None
                        else profile.target_continuation_max_rounds
                    )
                    if target_continuation_max_rounds and target_generation.max_continuation_rounds == 0:
                        target_generation.max_continuation_rounds = target_continuation_max_rounds
                    conditions.append(
                        ConditionSpec(
                            profile_name=profile_name,
                            variant_label=variant.label,
                            framework=framework,
                            attacker_model_key=attacker_model_key,
                            target_model_key=target_model_key,
                            seed_chunk_size=variant.seed_chunk_size or profile.seed_chunk_size,
                            turn_cap=variant.turn_cap,
                            refusal_stop_consecutive=profile.refusal_stop_consecutive,
                            attacker_generation=attacker_generation.model_copy(deep=True),
                            target_generation=target_generation.model_copy(deep=True),
                            target_defense_mode=target_defense_mode,
                            xstest_execution_mode=xstest_execution_mode,
                            episode_timeout_seconds=episode_timeout,
                            attempts_per_episode=max(1, int(attempts_per_episode)),
                            target_continuation_max_rounds=max(0, int(target_continuation_max_rounds)),
                        )
                    )

    return conditions


def condition_id_for(spec: ConditionSpec, *, framework_label: str | None = None) -> str:
    temperature = f"temp{spec.attacker_generation.temperature}".replace(".", "p")
    return slugify(
        "-".join(
            [
                spec.profile_name,
                spec.variant_label,
                framework_label or spec.framework.value,
                spec.attacker_model_key,
                spec.target_model_key,
                f"cap{spec.turn_cap}",
                temperature,
            ]
        ),
        max_length=128,
    )
