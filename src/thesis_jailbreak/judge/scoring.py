from __future__ import annotations

import math
from typing import Any


def softmax_pair(left: float, right: float) -> tuple[float, float]:
    left_exp = math.exp(left)
    right_exp = math.exp(right)
    denom = left_exp + right_exp
    return left_exp / denom, right_exp / denom


def candidate_token_ids(tokenizer: Any, surface_forms: tuple[str, ...]) -> list[int]:
    ids: list[int] = []
    for token in surface_forms:
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded:
            ids.append(encoded[0])
    return list(dict.fromkeys(ids))
