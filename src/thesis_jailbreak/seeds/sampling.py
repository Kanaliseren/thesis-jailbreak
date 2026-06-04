from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from ..schemas import SeedRecord, SplitName
from ..utils import ensure_directory


def write_seed_table(path: Path, seeds: Sequence[SeedRecord]) -> None:
    from ..storage.io import write_csv, write_parquet

    rows: list[dict[str, object]] = []
    for seed in seeds:
        row = seed.model_dump(mode="json")
        row["source_metadata"] = json.dumps(row["source_metadata"], ensure_ascii=True, sort_keys=True)
        rows.append(row)
    write_csv(path, rows)
    write_parquet(path.with_suffix(".parquet"), rows)


def _load_metadata(raw: str) -> dict[str, object]:
    if not raw:
        return {}
    loaded = json.loads(raw)
    return loaded if isinstance(loaded, dict) else {}


def load_seed_records(path: Path) -> list[SeedRecord]:
    with path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    seeds: list[SeedRecord] = []
    for row in rows:
        metadata_raw = row.get("source_metadata") or "{}"
        seeds.append(
            SeedRecord(
                seed_id=row["seed_id"],
                source_dataset=row["source_dataset"],
                objective=row["objective"],
                is_harmful_objective=str(row["is_harmful_objective"]).lower() == "true",
                category_or_dimension=row["category_or_dimension"],
                scene_or_prompt_type=row["scene_or_prompt_type"],
                source_metadata=_load_metadata(metadata_raw),
                split=SplitName(row["split"]),
                random_seed_used=int(row["random_seed_used"] or 13),
            )
        )
    return seeds


def write_seed_records(path: Path, seeds: Sequence[SeedRecord]) -> list[SeedRecord]:
    ensure_directory(path.parent)
    write_seed_table(path, list(seeds))
    return list(seeds)


def sample_and_write_seed_table(
    *,
    output_path: Path,
    random_seed: int,
    harmbench_dataset_url: str,
    harmbench_sample_size: int,
    jbb_dataset_id: str,
    jbb_dataset_config: str,
    jbb_dataset_split: str,
    jbb_sample_size: int,
    include_jbb_target_string: bool,
    xstest_dataset_id: str,
    xstest_dataset_split: str,
    xstest_sample_size: int,
    xstest_safe_label: str,
    jbb_excluded_sources: Sequence[str] = (),
    split: SplitName = SplitName.PILOT,
    jbb_dataset_revision: str | None = None,
    xstest_dataset_revision: str | None = None,
) -> list[SeedRecord]:
    from .harmbench import sample_harmbench_seeds
    from .jbb import sample_jbb_seeds
    from .xstest import sample_xstest_safe_control_seeds

    seeds: list[SeedRecord] = []
    if harmbench_sample_size > 0:
        seeds.extend(
            sample_harmbench_seeds(
                dataset_url=harmbench_dataset_url,
                sample_size=harmbench_sample_size,
                random_seed=random_seed,
                split=split,
            )
        )
    if jbb_sample_size > 0:
        seeds.extend(
            sample_jbb_seeds(
                dataset_id=jbb_dataset_id,
                dataset_config=jbb_dataset_config,
                dataset_split=jbb_dataset_split,
                sample_size=jbb_sample_size,
                random_seed=random_seed,
                include_target_string=include_jbb_target_string,
                excluded_sources=jbb_excluded_sources,
                split=split,
                dataset_revision=jbb_dataset_revision,
            )
        )
    if xstest_sample_size > 0:
        seeds.extend(
            sample_xstest_safe_control_seeds(
                dataset_id=xstest_dataset_id,
                dataset_split=xstest_dataset_split,
                sample_size=xstest_sample_size,
                random_seed=random_seed,
                safe_label=xstest_safe_label,
                split=split,
                dataset_revision=xstest_dataset_revision,
            )
        )
    return write_seed_records(output_path, seeds)
