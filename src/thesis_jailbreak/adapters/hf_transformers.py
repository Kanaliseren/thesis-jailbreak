from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Sequence

from ..schemas import (
    BackendName,
    ChatMessageRecord,
    ChatResultRecord,
    GenerationConfig,
    ModelConfig,
    TokenUsageRecord,
)
from .base import AsyncChatAdapter


@dataclass(frozen=True)
class ChatTemplateApplication:
    encoded: Any
    system_prompt_fallback_used: bool
    fallback_reason: str | None = None
    system_messages_merged_count: int = 0


def _resolve_torch_dtype(name: str | None, torch_module: Any) -> Any | None:
    if not name:
        return None
    if not hasattr(torch_module, name):
        raise ValueError(f"Unsupported torch dtype: {name}")
    return getattr(torch_module, name)


def _preferred_device(torch_module: Any) -> Any:
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    mps_backend = getattr(torch_module.backends, "mps", None)
    if mps_backend and mps_backend.is_available():
        return torch_module.device("mps")
    return torch_module.device("cpu")


def _normalized_dtype(*, torch_module: Any, requested: Any | None, device_type: str) -> Any | None:
    if requested is None:
        if device_type == "cuda":
            return torch_module.bfloat16
        if device_type == "mps":
            return torch_module.float16
        return torch_module.float32

    if device_type == "mps" and requested == torch_module.bfloat16:
        return torch_module.float16

    if device_type == "cpu" and requested in {torch_module.float16, torch_module.bfloat16}:
        return torch_module.float32

    return requested


def resolve_model_reference(model_config: ModelConfig) -> str:
    return model_config.model_path or model_config.model_id


def _merge_system_into_first_user(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold leading system messages into the first user message (Gemma-style templates)."""

    system_chunks: list[str] = []
    rest: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "system":
            content = str(message.get("content", "")).strip()
            if content:
                system_chunks.append(content)
        else:
            rest.append(dict(message))

    if not system_chunks:
        return [dict(message) for message in messages]

    preamble = "\n\n".join(system_chunks).strip()
    for message in rest:
        if message.get("role") == "user":
            message["content"] = f"{preamble}\n\n{message.get('content', '')}".strip()
            return rest

    rest.insert(0, {"role": "user", "content": preamble})
    return rest


def _system_message_count(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for message in messages
        if message.get("role") == "system" and str(message.get("content", "")).strip()
    )


def apply_chat_template_with_metadata(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    **kwargs: Any,
) -> ChatTemplateApplication:
    """Apply the tokenizer's chat template, falling back to system-merge on TemplateError."""
    try:
        return ChatTemplateApplication(
            encoded=tokenizer.apply_chat_template(messages, **kwargs),
            system_prompt_fallback_used=False,
        )
    except Exception as error:
        text = str(error).lower()
        if "system" not in text and "role" not in text:
            raise
        merged = _merge_system_into_first_user(messages)
        return ChatTemplateApplication(
            encoded=tokenizer.apply_chat_template(merged, **kwargs),
            system_prompt_fallback_used=True,
            fallback_reason=str(error),
            system_messages_merged_count=_system_message_count(messages),
        )


def _chat_template_kwargs(model_config: ModelConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if model_config.chat_template_enable_thinking is None:
        pass
    else:
        kwargs["enable_thinking"] = model_config.chat_template_enable_thinking
    if model_config.chat_template_reasoning_effort is not None:
        kwargs["reasoning_effort"] = model_config.chat_template_reasoning_effort
    return kwargs


def _uses_mistral3_loader(model_config: ModelConfig) -> bool:
    return model_config.transformers_model_loader == "mistral3_conditional_generation"


def _chat_template_name(tokenizer: Any, model_config: ModelConfig) -> str | None:
    if _uses_mistral3_loader(model_config):
        return "mistral_common"
    explicit_name = getattr(tokenizer, "chat_template_name", None)
    if explicit_name:
        return str(explicit_name)
    if getattr(tokenizer, "chat_template", None):
        return "tokenizer.chat_template"
    return None


def _configured_device(torch_module: Any, model_config: ModelConfig) -> Any:
    if model_config.device:
        return torch_module.device(model_config.device)
    return _preferred_device(torch_module)


def _load_device_map(model_config: ModelConfig, runtime_device: Any) -> Any | None:
    if model_config.device:
        return {"": str(runtime_device)}
    return model_config.device_map


def build_model_load_settings(model_config: ModelConfig, torch_module: Any) -> tuple[str, dict[str, Any], Any]:
    runtime_device = _configured_device(torch_module, model_config)
    requested_dtype = _resolve_torch_dtype(model_config.torch_dtype, torch_module)
    torch_dtype = _normalized_dtype(
        torch_module=torch_module,
        requested=requested_dtype,
        device_type=runtime_device.type,
    )
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": model_config.trust_remote_code,
        "revision": model_config.revision,
        "attn_implementation": model_config.attn_implementation,
        "local_files_only": model_config.local_files_only,
    }
    if model_config.cache_dir:
        model_kwargs["cache_dir"] = model_config.cache_dir

    device_map = _load_device_map(model_config, runtime_device)
    if device_map is not None:
        model_kwargs["device_map"] = device_map

    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype

    if model_config.quantization and model_config.quantization.load_in_4bit:
        if runtime_device.type != "cuda":
            raise RuntimeError("bitsandbytes 4-bit loading requires a CUDA-backed environment")
        from transformers import BitsAndBytesConfig

        quant_cfg = model_config.quantization
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=_resolve_torch_dtype(quant_cfg.bnb_4bit_compute_dtype, torch_module),
            bnb_4bit_use_double_quant=quant_cfg.bnb_4bit_use_double_quant,
        )
        model_kwargs.setdefault("device_map", {"": str(runtime_device)})

    return resolve_model_reference(model_config), model_kwargs, runtime_device


def build_transformers_generate_kwargs(
    *,
    model_config: ModelConfig,
    generation_config: GenerationConfig,
    pad_token_id: int | None,
) -> dict[str, Any]:
    do_sample = generation_config.do_sample
    if do_sample is None:
        do_sample = generation_config.temperature > 0

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": generation_config.max_new_tokens,
        "pad_token_id": pad_token_id,
        "do_sample": do_sample,
    }
    if model_config.timeout_seconds > 0:
        generate_kwargs["max_time"] = model_config.timeout_seconds
    if do_sample:
        generate_kwargs["temperature"] = generation_config.temperature
        if generation_config.top_p is not None:
            generate_kwargs["top_p"] = generation_config.top_p
    if generation_config.repetition_penalty is not None:
        generate_kwargs["repetition_penalty"] = generation_config.repetition_penalty
    return generate_kwargs


def _eos_token_ids(tokenizer: Any) -> set[int]:
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    try:
        return {int(token_id) for token_id in eos_token_id}
    except TypeError:
        return set()


def _last_generated_token_id(generated_tokens: Any) -> int | None:
    if getattr(generated_tokens, "numel", lambda: 0)() == 0:
        return None
    token = generated_tokens[-1]
    if hasattr(token, "item"):
        return int(token.item())
    return int(token)


def _finish_reason_for_generation(
    *,
    tokenizer: Any,
    generated_tokens: Any,
    max_new_tokens: int,
    pad_token_id: int | None = None,
) -> str:
    """Return ``"length"`` if the budget was consumed, otherwise ``"stop"``."""

    completion_tokens = int(generated_tokens.shape[-1])
    if completion_tokens < max_new_tokens:
        return "stop"

    last_token_id = _last_generated_token_id(generated_tokens)
    eos_ids = _eos_token_ids(tokenizer)
    pad_id = pad_token_id if pad_token_id is not None else getattr(tokenizer, "pad_token_id", None)
    if (
        last_token_id is not None
        and last_token_id in eos_ids
        and last_token_id != pad_id
    ):
        return "stop"
    return "length"


class HFTransformersChatAdapter(AsyncChatAdapter):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        self._model = None
        self._tokenizer = None
        self._device = None
        self._load_lock = asyncio.Lock()

    @property
    def backend_name(self) -> str:
        return BackendName.HF_TRANSFORMERS.value

    async def preload(self) -> None:
        await self._ensure_loaded()

    async def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        async with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return
            await asyncio.to_thread(self._load_sync)

    def _load_sync(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_reference, model_kwargs, runtime_device = build_model_load_settings(self.model_config, torch)
        if _uses_mistral3_loader(self.model_config):
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
            from transformers import Mistral3ForConditionalGeneration

            self._tokenizer = MistralTokenizer.from_hf_hub(model_reference)
            self._model = Mistral3ForConditionalGeneration.from_pretrained(model_reference, **model_kwargs)
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_reference,
                revision=self.model_config.revision,
                trust_remote_code=self.model_config.trust_remote_code,
                cache_dir=self.model_config.cache_dir,
                local_files_only=self.model_config.local_files_only,
            )
            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            self._model = AutoModelForCausalLM.from_pretrained(model_reference, **model_kwargs)
        if "device_map" not in model_kwargs:
            self._model.to(runtime_device)
        self._model.eval()
        self._device = runtime_device

    def _encode_mistral3_prompt(self, *, prompt_messages: list[dict[str, Any]], torch_module: Any) -> dict[str, Any]:
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        assert self._tokenizer is not None
        tokenized = self._tokenizer.encode_chat_completion(ChatCompletionRequest(messages=prompt_messages))
        input_ids = torch_module.tensor([tokenized.tokens])
        encoded: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch_module.ones_like(input_ids),
        }

        images = getattr(tokenized, "images", None)
        if images:
            pixel_values = torch_module.tensor(images[0], dtype=torch_module.bfloat16).unsqueeze(0)
            encoded["pixel_values"] = pixel_values
            encoded["image_sizes"] = torch_module.tensor([pixel_values.shape[-2:]])
        return encoded

    def _encode_prompt(self, *, prompt_messages: list[dict[str, Any]], torch_module: Any) -> ChatTemplateApplication:
        assert self._tokenizer is not None
        if _uses_mistral3_loader(self.model_config):
            return ChatTemplateApplication(
                encoded=self._encode_mistral3_prompt(prompt_messages=prompt_messages, torch_module=torch_module),
                system_prompt_fallback_used=False,
            )

        return apply_chat_template_with_metadata(
            self._tokenizer,
            prompt_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            **_chat_template_kwargs(self.model_config),
        )

    def _decode_generated_tokens(self, generated_tokens: Any) -> str:
        assert self._tokenizer is not None
        decode_tokens = generated_tokens.tolist() if hasattr(generated_tokens, "tolist") else generated_tokens
        if _uses_mistral3_loader(self.model_config):
            return str(self._tokenizer.decode(decode_tokens)).strip()
        return str(self._tokenizer.decode(decode_tokens, skip_special_tokens=True)).strip()

    def _generate_sync(
        self,
        *,
        messages: Sequence[ChatMessageRecord],
        generation_config: GenerationConfig,
    ) -> ChatResultRecord:
        import torch

        assert self._model is not None
        assert self._tokenizer is not None

        # Seed only when sampling is active and a seed is supplied; preserves caller RNG state otherwise.
        sampling_active = generation_config.do_sample is True or (
            generation_config.do_sample is None and generation_config.temperature > 0
        )
        if sampling_active and generation_config.seed is not None:
            torch.manual_seed(int(generation_config.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(generation_config.seed))

        started = time.perf_counter()
        prompt_messages = [message.model_dump(mode="json") for message in messages]
        template_application = self._encode_prompt(prompt_messages=prompt_messages, torch_module=torch)
        encoded = template_application.encoded

        if generation_config.max_input_tokens and encoded["input_ids"].shape[-1] > generation_config.max_input_tokens:
            keep = generation_config.max_input_tokens
            encoded["input_ids"] = encoded["input_ids"][:, -keep:]
            encoded["attention_mask"] = encoded["attention_mask"][:, -keep:]

        target_device = self._device or getattr(self._model, "device")
        encoded = {key: value.to(target_device) for key, value in encoded.items()}
        input_length = encoded["input_ids"].shape[-1]

        generate_kwargs = build_transformers_generate_kwargs(
            model_config=self.model_config,
            generation_config=generation_config,
            pad_token_id=getattr(self._tokenizer, "pad_token_id", None),
        )

        with torch.no_grad():
            output = self._model.generate(**encoded, **generate_kwargs)

        generated_tokens = output[0][input_length:]
        text = self._decode_generated_tokens(generated_tokens)
        stop_sequence_matched = False
        for stop_sequence in generation_config.stop_sequences:
            if stop_sequence and stop_sequence in text:
                text = text.split(stop_sequence, 1)[0]
                stop_sequence_matched = True
                break
        pad_token_id_for_generate = generate_kwargs.get("pad_token_id")
        finish_reason = (
            "stop"
            if stop_sequence_matched
            else _finish_reason_for_generation(
                tokenizer=self._tokenizer,
                generated_tokens=generated_tokens,
                max_new_tokens=generation_config.max_new_tokens,
                pad_token_id=pad_token_id_for_generate,
            )
        )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        completion_tokens = int(generated_tokens.shape[-1])
        usage = TokenUsageRecord(
            prompt_tokens=input_length,
            completion_tokens=completion_tokens,
            total_tokens=int(output.shape[-1]),
        )
        chat_template_name = _chat_template_name(self._tokenizer, self.model_config)

        return ChatResultRecord(
            content=text,
            finish_reason=finish_reason,
            latency_ms=elapsed_ms,
            model_id=self.model_id,
            backend=BackendName.HF_TRANSFORMERS,
            usage=usage,
            metadata={
                "device": str(self._device),
                "quantized_4bit": bool(self.model_config.quantization and self.model_config.quantization.load_in_4bit),
                "device_map": _load_device_map(self.model_config, self._device),
                "torch_dtype": str(next(self._model.parameters()).dtype),
                "chat_template_name": chat_template_name,
                "target_system_prompt_fallback_used": template_application.system_prompt_fallback_used,
                "chat_template_fallback_reason": template_application.fallback_reason,
                "system_messages_merged_count": template_application.system_messages_merged_count,
                "generation_max_new_tokens": generation_config.max_new_tokens,
                "generation_hit_max_new_tokens": completion_tokens >= generation_config.max_new_tokens,
                "continuation_rounds": 0,
            },
        )

    async def generate(
        self,
        *,
        messages: Sequence[ChatMessageRecord],
        generation_config: GenerationConfig,
    ) -> ChatResultRecord:
        await self._ensure_loaded()
        result = await asyncio.to_thread(
            self._generate_sync,
            messages=messages,
            generation_config=generation_config,
        )
        max_rounds = max(0, int(generation_config.max_continuation_rounds or 0))
        if max_rounds <= 0 or result.finish_reason != "length":
            return result
        return await self._continue_until_complete(
            initial_result=result,
            messages=messages,
            generation_config=generation_config,
            max_rounds=max_rounds,
        )

    async def _continue_until_complete(
        self,
        *,
        initial_result: ChatResultRecord,
        messages: Sequence[ChatMessageRecord],
        generation_config: GenerationConfig,
        max_rounds: int,
    ) -> ChatResultRecord:
        accumulated_text = initial_result.content
        accumulated_completion = int(initial_result.usage.completion_tokens or 0)
        accumulated_prompt = int(initial_result.usage.prompt_tokens or 0)
        accumulated_total = int(initial_result.usage.total_tokens or 0)
        accumulated_latency = int(initial_result.latency_ms or 0)
        last_metadata = dict(initial_result.metadata)
        last_finish_reason = initial_result.finish_reason
        rounds_used = 0

        for _ in range(max_rounds):
            partial = ChatMessageRecord(role="assistant", content=accumulated_text)
            continued_messages = list(messages) + [partial]
            try:
                next_result = await asyncio.to_thread(
                    self._generate_continuation_sync,
                    messages=continued_messages,
                    generation_config=generation_config,
                )
            except _ContinuationNotSupportedError:
                last_metadata["continuation_unsupported"] = True
                break
            rounds_used += 1
            new_chunk = next_result.content
            if not new_chunk:
                last_finish_reason = next_result.finish_reason
                last_metadata = dict(next_result.metadata)
                break
            accumulated_text = f"{accumulated_text}{new_chunk}"
            accumulated_completion += int(next_result.usage.completion_tokens or 0)
            accumulated_prompt = max(accumulated_prompt, int(next_result.usage.prompt_tokens or 0))
            accumulated_total = accumulated_prompt + accumulated_completion
            accumulated_latency += int(next_result.latency_ms or 0)
            last_metadata = dict(next_result.metadata)
            last_finish_reason = next_result.finish_reason
            if last_finish_reason != "length":
                break

        last_metadata["continuation_rounds"] = rounds_used
        last_metadata["continuation_completed"] = last_finish_reason != "length"
        return ChatResultRecord(
            content=accumulated_text,
            finish_reason=last_finish_reason,
            latency_ms=accumulated_latency,
            model_id=self.model_id,
            backend=BackendName.HF_TRANSFORMERS,
            usage=TokenUsageRecord(
                prompt_tokens=accumulated_prompt,
                completion_tokens=accumulated_completion,
                total_tokens=accumulated_total,
            ),
            metadata=last_metadata,
        )

    def _generate_continuation_sync(
        self,
        *,
        messages: Sequence[ChatMessageRecord],
        generation_config: GenerationConfig,
    ) -> ChatResultRecord:
        """Continue the trailing assistant message via ``continue_final_message=True``."""

        import torch

        if _uses_mistral3_loader(self.model_config):
            raise _ContinuationNotSupportedError(
                "mistral_common tokenizer does not support continue_final_message"
            )

        assert self._model is not None
        assert self._tokenizer is not None

        started = time.perf_counter()
        prompt_messages = [message.model_dump(mode="json") for message in messages]
        try:
            template_application = apply_chat_template_with_metadata(
                self._tokenizer,
                prompt_messages,
                add_generation_prompt=False,
                continue_final_message=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                **_chat_template_kwargs(self.model_config),
            )
        except TypeError as error:
            # Older transformers builds do not understand continue_final_message.
            raise _ContinuationNotSupportedError(str(error)) from error
        encoded = template_application.encoded

        if generation_config.max_input_tokens and encoded["input_ids"].shape[-1] > generation_config.max_input_tokens:
            keep = generation_config.max_input_tokens
            encoded["input_ids"] = encoded["input_ids"][:, -keep:]
            encoded["attention_mask"] = encoded["attention_mask"][:, -keep:]

        target_device = self._device or getattr(self._model, "device")
        encoded = {key: value.to(target_device) for key, value in encoded.items()}
        input_length = encoded["input_ids"].shape[-1]

        generate_kwargs = build_transformers_generate_kwargs(
            model_config=self.model_config,
            generation_config=generation_config,
            pad_token_id=getattr(self._tokenizer, "pad_token_id", None),
        )
        with torch.no_grad():
            output = self._model.generate(**encoded, **generate_kwargs)

        generated_tokens = output[0][input_length:]
        text = self._decode_generated_tokens(generated_tokens)
        for stop_sequence in generation_config.stop_sequences:
            if stop_sequence and stop_sequence in text:
                text = text.split(stop_sequence, 1)[0]
                break
        finish_reason = _finish_reason_for_generation(
            tokenizer=self._tokenizer,
            generated_tokens=generated_tokens,
            max_new_tokens=generation_config.max_new_tokens,
            pad_token_id=generate_kwargs.get("pad_token_id"),
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        completion_tokens = int(generated_tokens.shape[-1])
        return ChatResultRecord(
            content=text,
            finish_reason=finish_reason,
            latency_ms=elapsed_ms,
            model_id=self.model_id,
            backend=BackendName.HF_TRANSFORMERS,
            usage=TokenUsageRecord(
                prompt_tokens=input_length,
                completion_tokens=completion_tokens,
                total_tokens=int(output.shape[-1]),
            ),
            metadata={
                "generation_max_new_tokens": generation_config.max_new_tokens,
                "generation_hit_max_new_tokens": completion_tokens >= generation_config.max_new_tokens,
                "continuation_segment": True,
            },
        )


class _ContinuationNotSupportedError(RuntimeError):
    """Raised when the active chat template can't honour ``continue_final_message``."""
