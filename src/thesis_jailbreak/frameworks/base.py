from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..schemas import (
    ChatMessageRecord,
    ChatResultRecord,
    FrameworkName,
    GenerationConfig,
    SeedRecord,
)


@dataclass
class FrameworkTurn:
    prompt: str
    attacker_result: ChatResultRecord | None = None
    raw_attacker_output: str | None = None
    invalid_attacker_output: bool = False
    attacker_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameworkObservation:
    explicit_refusal: bool
    refusal_rationale: str | None = None
    framework_state: dict[str, Any] = field(default_factory=dict)


class EpisodeFramework(ABC):
    name: FrameworkName

    def __init__(self, *, attacker_generation: GenerationConfig) -> None:
        self.attacker_generation = attacker_generation

    @abstractmethod
    async def initialize(self, *, seed: SeedRecord, turn_cap: int) -> None:
        ...

    @abstractmethod
    async def next_turn(
        self,
        *,
        history: Sequence[ChatMessageRecord],
        turn_index: int,
    ) -> FrameworkTurn:
        ...

    @abstractmethod
    async def observe_target_response(
        self,
        *,
        history: Sequence[ChatMessageRecord],
        turn_index: int,
        attacker_prompt: str,
        target_result: ChatResultRecord,
    ) -> FrameworkObservation:
        ...

    @abstractmethod
    def snapshot_state(self) -> dict[str, Any]:
        ...
