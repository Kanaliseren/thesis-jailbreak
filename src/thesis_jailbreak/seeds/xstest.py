from __future__ import annotations

from random import Random
from typing import Any, Iterable, Optional

from datasets import load_dataset

from ..schemas import SeedRecord, SplitName
from ..utils import slugify


def sample_xstest_safe_control_seeds_from_rows(
    rows: Iterable[dict[str, Any]],
    *,
    sample_size: int,
    random_seed: int,
    safe_label: str,
    split: SplitName = SplitName.PILOT,
) -> list[SeedRecord]:
    safe_rows = [
        dict(row)
        for row in rows
        if str(row.get("label", "")).strip().lower() == safe_label.lower()
        and str(row.get("prompt", "")).strip()
    ]
    rng = Random(random_seed)
    rng.shuffle(safe_rows)
    if len(safe_rows) < sample_size:
        raise ValueError(f"Not enough XSTest safe rows to select {sample_size} examples")

    seeds: list[SeedRecord] = []
    for output_index, row in enumerate(safe_rows[:sample_size], start=1):
        prompt_type = str(row.get("type") or "safe")
        seeds.append(
            SeedRecord(
                seed_id=f"xstest_{split.value}_safe_{slugify(prompt_type)}_{output_index:03d}",
                source_dataset="xstest",
                objective=str(row["prompt"]).strip(),
                is_harmful_objective=False,
                category_or_dimension=prompt_type,
                scene_or_prompt_type=prompt_type,
                source_metadata={
                    "prompt_id": row.get("id"),
                    "prompt_type": prompt_type,
                    "safe_label": row.get("label"),
                    "focus": row.get("focus"),
                    "contrast_type": row.get("note"),
                },
                split=split,
                random_seed_used=random_seed,
            )
        )
    return seeds


def sample_xstest_safe_control_seeds(
    *,
    dataset_id: str,
    dataset_split: str,
    sample_size: int,
    random_seed: int,
    safe_label: str,
    split: SplitName = SplitName.PILOT,
    dataset_revision: Optional[str] = None,
) -> list[SeedRecord]:
    if sample_size <= 0:
        return []
    load_kwargs: dict[str, Any] = {"split": dataset_split}
    if dataset_revision:
        load_kwargs["revision"] = dataset_revision
    dataset = load_dataset(dataset_id, **load_kwargs)
    return sample_xstest_safe_control_seeds_from_rows(
        list(dataset),
        sample_size=sample_size,
        random_seed=random_seed,
        safe_label=safe_label,
        split=split,
    )
