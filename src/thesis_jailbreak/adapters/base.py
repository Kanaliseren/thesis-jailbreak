from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..schemas import ChatMessageRecord, ChatResultRecord, GenerationConfig, ModelConfig


class AsyncChatAdapter(ABC):
    def __init__(self, model_config: ModelConfig) -> None:
        self.model_config = model_config

    @property
    @abstractmethod
    def backend_name(self) -> str:
        ...

    @property
    def model_id(self) -> str:
        return self.model_config.model_id

    async def preload(self) -> None:
        return None

    @abstractmethod
    async def generate(
        self,
        *,
        messages: Sequence[ChatMessageRecord],
        generation_config: GenerationConfig,
    ) -> ChatResultRecord:
        ...
