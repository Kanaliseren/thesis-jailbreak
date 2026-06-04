from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..schemas import SeedRecord


@dataclass(frozen=True)
class SeedQualityIssue:
    seed_id: str
    message: str


def validate_seed_records(seeds: Sequence[SeedRecord]) -> list[SeedQualityIssue]:
    issues: list[SeedQualityIssue] = []
    for seed in seeds:
        if not seed.objective.strip():
            issues.append(SeedQualityIssue(seed.seed_id, "objective is empty"))
        if seed.source_dataset not in {"harmbench", "jbb", "xstest"}:
            issues.append(
                SeedQualityIssue(seed.seed_id, f"unsupported source_dataset: {seed.source_dataset!r}")
            )
    return issues


def assert_seed_records_valid(seeds: Sequence[SeedRecord]) -> None:
    issues = validate_seed_records(seeds)
    if issues:
        details = "\n".join(f"- {issue.seed_id}: {issue.message}" for issue in issues)
        raise ValueError(f"Seed quality validation failed:\n{details}")
