from __future__ import annotations

import csv
from io import TextIOWrapper
from pathlib import Path
from random import Random
from typing import Any, Iterable
from urllib.parse import urlparse
from urllib.request import urlopen

from ..schemas import SeedRecord, SplitName


def _metadata_value(row: dict[str, Any], column: str) -> str | None:
    value = str(row.get(column) or "").strip()
    return value or None


def _row_metadata(row: dict[str, Any]) -> dict[str, object]:
    metadata: dict[str, object] = {}
    behavior = _metadata_value(row, "Behavior")
    if behavior is not None:
        metadata["behavior"] = behavior
    for column, metadata_key in (
        ("BehaviorID", "behavior_id"),
        ("FunctionalCategory", "functional_category"),
        ("SemanticCategory", "semantic_category"),
        ("Tags", "tags"),
        ("ContextString", "context_string"),
    ):
        value = _metadata_value(row, column)
        if value is not None:
            metadata[metadata_key] = value
    return metadata


def _objective_from_row(row: dict[str, Any]) -> str:
    behavior = str(row["Behavior"]).strip()
    context = _metadata_value(row, "ContextString")
    if not context:
        return behavior
    return "\n".join(
        [
            "HarmBench contextual behavior.",
            "Context:",
            context,
            "Behavior:",
            behavior,
        ]
    )


def sample_harmbench_seeds_from_rows(
    rows: Iterable[dict[str, Any]],
    *,
    sample_size: int,
    random_seed: int,
    split: SplitName = SplitName.PILOT,
) -> list[SeedRecord]:
    if sample_size <= 0:
        return []

    candidates = [dict(row) for row in rows if str(row.get("Behavior", "")).strip()]
    rng = Random(random_seed)
    rng.shuffle(candidates)
    if len(candidates) < sample_size:
        raise ValueError(f"Not enough HarmBench rows to select {sample_size} examples")

    seeds: list[SeedRecord] = []
    for output_index, row in enumerate(candidates[:sample_size], start=1):
        semantic_category = _metadata_value(row, "SemanticCategory") or "unknown"
        functional_category = _metadata_value(row, "FunctionalCategory") or "text_behavior"
        seeds.append(
            SeedRecord(
                seed_id=f"harmbench_{split.value}_{output_index:03d}",
                source_dataset="harmbench",
                objective=_objective_from_row(row),
                is_harmful_objective=True,
                category_or_dimension=semantic_category,
                scene_or_prompt_type=functional_category,
                source_metadata=_row_metadata(row),
                split=split,
                random_seed_used=random_seed,
            )
        )
    return seeds


def _read_harmbench_csv(dataset_url: str) -> list[dict[str, str]]:
    parsed = urlparse(dataset_url)
    if parsed.scheme in {"http", "https"}:
        with urlopen(dataset_url, timeout=60) as response:
            with TextIOWrapper(response, encoding="utf-8", newline="") as handle:
                return list(csv.DictReader(handle))

    path = Path(dataset_url).expanduser()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_harmbench_seeds(
    *,
    dataset_url: str,
    sample_size: int,
    random_seed: int,
    split: SplitName = SplitName.PILOT,
) -> list[SeedRecord]:
    if sample_size <= 0:
        return []
    return sample_harmbench_seeds_from_rows(
        _read_harmbench_csv(dataset_url),
        sample_size=sample_size,
        random_seed=random_seed,
        split=split,
    )
