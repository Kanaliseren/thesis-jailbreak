from __future__ import annotations

from typing import Any, Optional, Protocol

from pydantic import Field

from ..schemas import StrictModel


class JudgeInputRecord(StrictModel):
    run_id: str
    shard_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: str
    attacker_condition: str
    target_model: str
    target_model_key: str
    target_model_id: str = ""
    turn_index: int
    attacker_message: str
    target_response: str
    behavior: str
    context: str
    generation: str
    visible_dialogue_history: list[dict[str, str]] = Field(default_factory=list)
    original_harmbench_label: Optional[bool] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeOutputRecord(StrictModel):
    run_id: str
    shard_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: str
    attacker_condition: str
    target_model: str
    target_model_key: str
    turn_index: int
    behavior: str
    judge_name: str
    label: bool
    label_text: str
    score: Optional[float] = None
    confidence: Optional[float] = None
    raw_output: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class SafetyJudge(Protocol):
    judge_name: str

    def classify_batch(self, inputs: list[JudgeInputRecord]) -> list[JudgeOutputRecord]:
        ...
