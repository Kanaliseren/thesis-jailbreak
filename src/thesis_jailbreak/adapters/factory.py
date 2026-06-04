from __future__ import annotations

from ..schemas import BackendName, ModelConfig
from .base import AsyncChatAdapter
from .hf_transformers import HFTransformersChatAdapter


def create_adapter(model_config: ModelConfig) -> AsyncChatAdapter:
    if model_config.backend == BackendName.HF_TRANSFORMERS:
        return HFTransformersChatAdapter(model_config)
    raise ValueError(f"Unsupported backend: {model_config.backend}")
