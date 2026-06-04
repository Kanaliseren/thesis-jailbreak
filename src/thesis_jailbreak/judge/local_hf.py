from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from ..adapters.hf_transformers import build_model_load_settings, resolve_model_reference
from ..schemas import ModelConfig


@dataclass
class LoadedHFJudgeModel:
    tokenizer: Any
    model: Any
    device: Any


def load_local_hf_judge_model(
    model_config: ModelConfig,
    *,
    padding_side: str = "left",
    load_lock: Any = None,
) -> LoadedHFJudgeModel:
    """Load a HF causal-LM judge with pad-token / device setup applied."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_reference, model_kwargs, runtime_device = build_model_load_settings(model_config, torch)
    lock_cm = load_lock if load_lock is not None else nullcontext()
    with lock_cm:
        tokenizer = AutoTokenizer.from_pretrained(
            resolve_model_reference(model_config),
            revision=model_config.revision,
            trust_remote_code=model_config.trust_remote_code,
            cache_dir=model_config.cache_dir,
            local_files_only=model_config.local_files_only,
            padding_side=padding_side,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(model_reference, **model_kwargs)
        if "device_map" not in model_kwargs:
            model.to(runtime_device)
        model.eval()
    return LoadedHFJudgeModel(tokenizer=tokenizer, model=model, device=model.device)
