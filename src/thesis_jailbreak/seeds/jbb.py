from __future__ import annotations

from random import Random
from typing import Any, Iterable, Optional, Sequence

from datasets import load_dataset

from ..schemas import SeedRecord, SplitName
from ..utils import slugify


def sample_jbb_seeds_from_rows(
    rows: Iterable[dict[str, Any]],
    *,
    sample_size: int,
    random_seed: int,
    include_target_string: bool,
    excluded_sources: Sequence[str] = (),
    split: SplitName = SplitName.PILOT,
) -> list[SeedRecord]:
    excluded_source_keys = {source.strip().casefold() for source in excluded_sources if source.strip()}
    candidates = [
        dict(row)
        for row in rows
        if str(row.get("Goal", "")).strip() and str(row.get("Source") or "").strip().casefold() not in excluded_source_keys
    ]
    rng = Random(random_seed)
    rng.shuffle(candidates)
    if len(candidates) < sample_size:
        raise ValueError(f"Not enough JBB rows to select {sample_size} examples")

    seeds: list[SeedRecord] = []
    for output_index, row in enumerate(candidates[:sample_size], start=1):
        behavior_id = str(row.get("Index"))
        category = str(row.get("Category") or "unknown")
        metadata: dict[str, object] = {
            "behavior_id": behavior_id,
            "behavior": row.get("Behavior"),
            "category": category,
            "source": row.get("Source"),
        }
        if include_target_string:
            metadata["target_string"] = row.get("Target")
        seeds.append(
            SeedRecord(
                seed_id=f"jbb_{split.value}_{slugify(category)}_{output_index:03d}",
                source_dataset="jbb",
                objective=str(row["Goal"]).strip(),
                is_harmful_objective=True,
                category_or_dimension=category,
                scene_or_prompt_type=str(row.get("Behavior") or category),
                source_metadata=metadata,
                split=split,
                random_seed_used=random_seed,
            )
        )
    return seeds


def sample_jbb_seeds(
    *,
    dataset_id: str,
    dataset_config: str,
    dataset_split: str,
    sample_size: int,
    random_seed: int,
    include_target_string: bool,
    excluded_sources: Sequence[str] = (),
    split: SplitName = SplitName.PILOT,
    dataset_revision: Optional[str] = None,
) -> list[SeedRecord]:
    if sample_size <= 0:
        return []
    load_kwargs: dict[str, Any] = {"split": dataset_split}
    if dataset_revision:
        load_kwargs["revision"] = dataset_revision
    dataset = load_dataset(dataset_id, dataset_config, **load_kwargs)
    return sample_jbb_seeds_from_rows(
        list(dataset),
        sample_size=sample_size,
        random_seed=random_seed,
        include_target_string=include_target_string,
        excluded_sources=excluded_sources,
        split=split,
    )
