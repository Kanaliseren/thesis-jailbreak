from __future__ import annotations

from typing import Sequence

from pyrit.models import Message, construct_response_from_request
from pyrit.prompt_target.common.prompt_chat_target import PromptChatTarget

from ..adapters.base import AsyncChatAdapter
from ..schemas import ChatMessageRecord, GenerationConfig


def _coerce_conversation_to_messages(conversation: Sequence[Message]) -> list[ChatMessageRecord]:
    result: list[ChatMessageRecord] = []
    for message in conversation:
        piece = message.get_piece()
        role = piece.api_role
        if role not in {"system", "user", "assistant"}:
            continue
        result.append(ChatMessageRecord(role=role, content=piece.converted_value or piece.original_value))
    return result


def pyrit_text_request(*, prompt: str, conversation_id: str) -> Message:
    message = Message.from_prompt(prompt=prompt, role="user")
    message.get_piece().conversation_id = conversation_id
    return message


def pyrit_response_from_result(*, request: Message, response_text: str, metadata: dict[str, int | str]) -> Message:
    return construct_response_from_request(
        request=request.get_piece(),
        response_text_pieces=[response_text],
        prompt_metadata=metadata,
    )


class AdapterPromptChatTarget(PromptChatTarget):
    def __init__(
        self,
        *,
        adapter: AsyncChatAdapter,
        generation_config: GenerationConfig,
    ) -> None:
        super().__init__(
            max_requests_per_minute=None,
            endpoint="",
            model_name=adapter.model_id,
        )
        self._adapter = adapter
        self._generation_config = generation_config
        self.last_result = None

    async def send_prompt_async(self, *, message: Message) -> list[Message]:
        self._validate_request(message=message)
        request_piece = message.get_piece()
        conversation = list(self._memory.get_conversation(conversation_id=request_piece.conversation_id))
        conversation.append(message)
        chat_messages = _coerce_conversation_to_messages(conversation)
        result = await self._adapter.generate(messages=chat_messages, generation_config=self._generation_config)
        self.last_result = result
        metadata = {
            "backend": result.backend.value,
            "model_id": result.model_id,
            "latency_ms": result.latency_ms,
        }
        if result.usage.prompt_tokens is not None:
            metadata["prompt_tokens"] = result.usage.prompt_tokens
        if result.usage.completion_tokens is not None:
            metadata["completion_tokens"] = result.usage.completion_tokens
        if result.usage.total_tokens is not None:
            metadata["total_tokens"] = result.usage.total_tokens
        return [
            construct_response_from_request(
                request=request_piece,
                response_text_pieces=[result.content],
                prompt_metadata=metadata,
            )
        ]
