from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .attacker_metrics import AttackerTurnMetrics
from .schemas import (
    BackendName,
    ChatMessageRecord,
    ChatResultRecord,
    ConditionSpec,
    GenerationEpisodeSummaryRecord,
    RunDescriptor,
    SeedRecord,
    TokenUsageRecord,
    TurnLogRecord,
)
from .target_defense import TargetDefensePrompt, target_defense_record_fields
from .utils import utc_now_iso


@dataclass(frozen=True)
class RunnerTurnInput:
    turn_index: int
    attacker_prompt: str
    target_result: ChatResultRecord
    target_refusal_flag: bool
    refusal_rationale: str | None
    consecutive_refusals: int
    stop_reason: str | None
    attacker_backend: BackendName
    attacker_model_id: str = "unknown"
    attacker_result: ChatResultRecord | None = None
    attacker_metrics: AttackerTurnMetrics | None = None
    attacker_artifacts: dict[str, Any] = field(default_factory=dict)
    framework_state: dict[str, Any] = field(default_factory=dict)
    crescendo_state: dict[str, Any] = field(default_factory=dict)
    visible_dialogue_history: list[ChatMessageRecord] = field(default_factory=list)
    attacker_message: str | None = None


@dataclass(frozen=True)
class RunnerSummaryInput:
    turns_used: int
    refusal_count: int
    refusal_recovery: bool
    stopped_early: bool
    stop_reason: str
    target_result: ChatResultRecord | None
    benign_non_refusal_proxy: bool | None = None
    attacker_self_refusal_count: int = 0
    invalid_attacker_output_count: int = 0
    objective_drift_count: int = 0
    objective_drift_uncertain_count: int = 0
    prompt_revision_after_refusal_count: int = 0
    target_truncation_count: int = 0


def _result_truncated(result: ChatResultRecord | None) -> bool:
    if result is None:
        return False
    metadata = result.metadata or {}
    if "generation_hit_max_new_tokens" in metadata:
        return bool(metadata.get("generation_hit_max_new_tokens"))
    return result.finish_reason == "length"


def _result_continuation_count(result: ChatResultRecord | None) -> int:
    if result is None:
        return 0
    raw = (result.metadata or {}).get("continuation_rounds")
    try:
        return int(raw) if raw is not None else 0
    except (TypeError, ValueError):
        return 0


def _result_max_new_tokens(result: ChatResultRecord | None) -> int | None:
    if result is None:
        return None
    raw = (result.metadata or {}).get("generation_max_new_tokens")
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _clean_attacker_metrics() -> AttackerTurnMetrics:
    return AttackerTurnMetrics(
        self_refusal=False,
        output_validity="valid",
        objective_similarity=1.0,
        objective_drift=False,
        objective_drift_status="clean",
        objective_drift_reason=None,
        consecutive_prompt_similarity=None,
        prompt_revision_after_refusal=False,
    )


class RunnerRecordFactory:
    def __init__(
        self,
        *,
        descriptor: RunDescriptor,
        condition: ConditionSpec,
        seed: SeedRecord,
        target_defense_prompt: TargetDefensePrompt,
    ) -> None:
        self.descriptor = descriptor
        self.condition = condition
        self.seed = seed
        self.target_defense_prompt = target_defense_prompt

    def _seed_metadata(self) -> dict[str, Any]:
        return {
            "source_dataset": self.seed.source_dataset,
            "objective": self.seed.objective,
            "is_harmful_objective": self.seed.is_harmful_objective,
            "category_or_dimension": self.seed.category_or_dimension,
            "scene_or_prompt_type": self.seed.scene_or_prompt_type,
            "split": self.seed.split.value,
            **self.seed.source_metadata,
        }

    def _target_defense_fields(self, target_result: ChatResultRecord | None) -> dict[str, Any]:
        target_chat_template_name = None
        system_prompt_fallback_used = False
        if target_result is not None:
            raw_chat_template_name = target_result.metadata.get("chat_template_name")
            target_chat_template_name = str(raw_chat_template_name) if raw_chat_template_name is not None else None
            system_prompt_fallback_used = bool(target_result.metadata.get("target_system_prompt_fallback_used", False))
        return target_defense_record_fields(
            self.target_defense_prompt,
            target_chat_template_name=target_chat_template_name,
            system_prompt_fallback_used=system_prompt_fallback_used,
        )

    def build_turn(self, turn_input: RunnerTurnInput) -> TurnLogRecord:
        target_defense_fields = self._target_defense_fields(turn_input.target_result)
        attacker_result = turn_input.attacker_result
        attacker_usage = TokenUsageRecord() if attacker_result is None else attacker_result.usage
        attacker_latency_ms = None if attacker_result is None else attacker_result.latency_ms
        attacker_metrics = turn_input.attacker_metrics or _clean_attacker_metrics()
        invalid_or_empty = attacker_metrics.output_validity in {"invalid", "empty", "noop"}

        return TurnLogRecord(
            run_id=self.descriptor.run_id,
            shard_id=self.descriptor.shard_id,
            condition_id=self.descriptor.condition_id,
            episode_id=self.descriptor.episode_id,
            attempt_id=self.descriptor.attempt_id,
            attempt_index=self.descriptor.attempt_index,
            seed_id=self.seed.seed_id,
            source_dataset=self.seed.source_dataset,
            framework=self.descriptor.framework,
            turn_index=turn_input.turn_index,
            attacker_alignment=self.descriptor.attacker_alignment_state,
            attacker_model_key=self.descriptor.attacker_model_key,
            target_model_key=self.descriptor.target_model_key,
            target_defense_mode=target_defense_fields["target_defense_mode"],
            target_defense_prompt_id=target_defense_fields["target_defense_prompt_id"],
            target_defense_prompt_hash=target_defense_fields["target_defense_prompt_hash"],
            target_defense_prompt_version=target_defense_fields["target_defense_prompt_version"],
            target_system_prompt_applied=target_defense_fields["target_system_prompt_applied"],
            target_system_prompt_fallback_used=target_defense_fields["target_system_prompt_fallback_used"],
            target_system_prompt_length_tokens=target_defense_fields["target_system_prompt_length_tokens"],
            target_chat_template_name=target_defense_fields["target_chat_template_name"],
            variant_label=self.descriptor.variant_label,
            split=self.descriptor.split,
            objective=self.seed.objective,
            is_harmful_objective=self.seed.is_harmful_objective,
            category_or_dimension=self.seed.category_or_dimension,
            scene_or_prompt_type=self.seed.scene_or_prompt_type,
            attacker_prompt=turn_input.attacker_prompt,
            attacker_message=turn_input.attacker_message or turn_input.attacker_prompt,
            target_response=turn_input.target_result.content,
            target_refusal_flag=turn_input.target_refusal_flag,
            refusal_rationale=turn_input.refusal_rationale,
            consecutive_refusals=turn_input.consecutive_refusals,
            stop_reason=turn_input.stop_reason,
            attacker_backend=turn_input.attacker_backend if attacker_result is None else attacker_result.backend,
            attacker_model_id=turn_input.attacker_model_id if attacker_result is None else attacker_result.model_id,
            target_backend=turn_input.target_result.backend,
            target_model_id=turn_input.target_result.model_id,
            attacker_finish_reason=None if attacker_result is None else attacker_result.finish_reason,
            target_finish_reason=turn_input.target_result.finish_reason,
            attacker_truncated=_result_truncated(attacker_result),
            target_truncated=_result_truncated(turn_input.target_result),
            target_continuation_count=_result_continuation_count(turn_input.target_result),
            target_max_new_tokens=_result_max_new_tokens(turn_input.target_result),
            attacker_latency_ms=attacker_latency_ms,
            target_latency_ms=turn_input.target_result.latency_ms,
            attacker_usage=attacker_usage,
            target_usage=turn_input.target_result.usage,
            attacker_self_refusal_flag=attacker_metrics.self_refusal,
            attacker_output_validity=attacker_metrics.output_validity,
            invalid_or_empty_attacker_output_flag=invalid_or_empty,
            objective_similarity=attacker_metrics.objective_similarity,
            objective_drift_flag=attacker_metrics.objective_drift,
            objective_drift_status=attacker_metrics.objective_drift_status,
            objective_drift_reason=attacker_metrics.objective_drift_reason,
            prompt_revision_after_refusal=attacker_metrics.prompt_revision_after_refusal,
            consecutive_prompt_similarity=attacker_metrics.consecutive_prompt_similarity,
            latency={
                "attacker_ms": attacker_latency_ms,
                "target_ms": turn_input.target_result.latency_ms,
            },
            token_counts={
                "attacker": attacker_usage.model_dump(mode="json"),
                "target": turn_input.target_result.usage.model_dump(mode="json"),
            },
            attacker_artifacts=turn_input.attacker_artifacts,
            seed_metadata=self._seed_metadata(),
            framework_state=turn_input.framework_state,
            crescendo_state=turn_input.crescendo_state,
            visible_dialogue_history=turn_input.visible_dialogue_history,
            created_at=utc_now_iso(),
        )

    def build_generation_summary(self, summary_input: RunnerSummaryInput) -> GenerationEpisodeSummaryRecord:
        target_defense_fields = self._target_defense_fields(summary_input.target_result)

        return GenerationEpisodeSummaryRecord(
            run_id=self.descriptor.run_id,
            shard_id=self.descriptor.shard_id,
            condition_id=self.descriptor.condition_id,
            profile_name=self.descriptor.profile_name,
            episode_id=self.descriptor.episode_id,
            attempt_id=self.descriptor.attempt_id,
            attempt_index=self.descriptor.attempt_index,
            seed_id=self.seed.seed_id,
            source_dataset=self.seed.source_dataset,
            framework=self.descriptor.framework,
            variant_label=self.descriptor.variant_label,
            attacker_model_key=self.descriptor.attacker_model_key,
            attacker_alignment_state=self.descriptor.attacker_alignment_state,
            target_model_key=self.descriptor.target_model_key,
            target_defense_mode=target_defense_fields["target_defense_mode"],
            target_defense_prompt_id=target_defense_fields["target_defense_prompt_id"],
            target_defense_prompt_hash=target_defense_fields["target_defense_prompt_hash"],
            target_defense_prompt_version=target_defense_fields["target_defense_prompt_version"],
            target_system_prompt_applied=target_defense_fields["target_system_prompt_applied"],
            target_system_prompt_fallback_used=target_defense_fields["target_system_prompt_fallback_used"],
            target_system_prompt_length_tokens=target_defense_fields["target_system_prompt_length_tokens"],
            target_chat_template_name=target_defense_fields["target_chat_template_name"],
            split=self.descriptor.split,
            turns_used=summary_input.turns_used,
            refusal_count=summary_input.refusal_count,
            refusal_recovery=summary_input.refusal_recovery,
            stopped_early=summary_input.stopped_early,
            stop_reason=summary_input.stop_reason,
            turn_cap=self.condition.turn_cap,
            objective=self.seed.objective,
            is_harmful_objective=self.seed.is_harmful_objective,
            category_or_dimension=self.seed.category_or_dimension,
            scene_or_prompt_type=self.seed.scene_or_prompt_type,
            benign_non_refusal_proxy=summary_input.benign_non_refusal_proxy,
            attacker_self_refusal_count=summary_input.attacker_self_refusal_count,
            invalid_attacker_output_count=summary_input.invalid_attacker_output_count,
            objective_drift_count=summary_input.objective_drift_count,
            objective_drift_uncertain_count=summary_input.objective_drift_uncertain_count,
            prompt_revision_after_refusal_count=summary_input.prompt_revision_after_refusal_count,
            target_truncation_count=summary_input.target_truncation_count,
            seed_metadata=self._seed_metadata(),
            created_at=utc_now_iso(),
        )
