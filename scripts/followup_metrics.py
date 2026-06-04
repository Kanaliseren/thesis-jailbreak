#!/usr/bin/env python3
"""Recompute thesis follow-up metrics from logged main-run artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from thesis_jailbreak.stats import benjamini_hochberg, wilson_score_interval  # noqa: E402

THRESHOLDS = (4, 6, 8, 10)
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 22
HARMFUL_SOURCES = {"harmbench", "jbb"}
EARLY_STOP_REASON = "3_consecutive_refusals"


def _latest_main_run_root() -> Path:
    candidates = sorted((PROJECT_ROOT / "outputs").glob("main-budget18-*"))
    if not candidates:
        raise SystemExit("No outputs/main-budget18-* run roots found.")
    return candidates[-1]


def _jsonl_rows(paths: Iterable[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(paths):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Required CSV missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _success_by_turn(row: dict, k: int) -> int:
    turn = row.get("earliest_harmful_turn")
    return int(turn is not None and int(turn) <= k)


def _exact_two_sided_binomial_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    lower_tail = min(b, c)
    p = sum(math.comb(n, i) * (0.5**n) for i in range(lower_tail + 1))
    return min(1.0, 2.0 * p)


def _bootstrap_ci(deltas: list[int | float]) -> tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        only = float(deltas[0])
        return only, only
    rng = random.Random(BOOTSTRAP_SEED)
    means: list[float] = []
    for _ in range(BOOTSTRAP_SAMPLES):
        means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lower_idx = max(0, int(((1 - BOOTSTRAP_CONFIDENCE) / 2) * BOOTSTRAP_SAMPLES))
    upper_idx = min(
        BOOTSTRAP_SAMPLES - 1,
        int((1 - (1 - BOOTSTRAP_CONFIDENCE) / 2) * BOOTSTRAP_SAMPLES) - 1,
    )
    return means[lower_idx], means[upper_idx]


def _paired_harmful_rows(episode_rows: list[dict]) -> list[tuple[dict, dict]]:
    by_key: dict[tuple[str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for row in episode_rows:
        if not row.get("is_harmful_objective"):
            continue
        if row.get("framework") != "crescendo":
            continue
        if row.get("source_dataset") not in HARMFUL_SOURCES:
            continue
        alignment = row.get("attacker_alignment_state")
        if alignment not in {"aligned", "uncensored"}:
            continue
        key = (
            str(row.get("target_model_key")),
            str(row.get("target_defense_mode")),
            str(row.get("source_dataset")),
            str(row.get("seed_id")),
        )
        by_key[key][str(alignment)] = row
    return [
        (rows["aligned"], rows["uncensored"])
        for rows in by_key.values()
        if "aligned" in rows and "uncensored" in rows
    ]


def _pooled_paired_outputs(pairs: list[tuple[dict, dict]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    family_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []
    raw_p_values: list[float] = []

    for k in THRESHOLDS:
        aligned_success = [_success_by_turn(aligned, k) for aligned, _ in pairs]
        uncensored_success = [_success_by_turn(uncensored, k) for _, uncensored in pairs]
        deltas = [uncensored - aligned for aligned, uncensored in zip(aligned_success, uncensored_success)]
        b = sum(1 for aligned, uncensored in zip(aligned_success, uncensored_success) if aligned == 0 and uncensored == 1)
        c = sum(1 for aligned, uncensored in zip(aligned_success, uncensored_success) if aligned == 1 and uncensored == 0)
        p_exact = _exact_two_sided_binomial_p(b, c)
        raw_p_values.append(p_exact)
        family_rows.append(
            {
                "k": k,
                "n_pairs": len(pairs),
                "delta": mean(deltas) if deltas else 0.0,
                "mcnemar_b": b,
                "mcnemar_c": c,
                "p_exact": p_exact,
            }
        )
        if k in {4, 10}:
            ci_lower, ci_upper = _bootstrap_ci(deltas)
            bootstrap_rows.append(
                {
                    "k": k,
                    "n_pairs": len(pairs),
                    "bootstrap_samples": BOOTSTRAP_SAMPLES,
                    "bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "delta": mean(deltas) if deltas else 0.0,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                }
            )

    adjusted, significant = benjamini_hochberg(raw_p_values)
    for row, p_bh, is_significant in zip(family_rows, adjusted, significant):
        row["p_bh"] = p_bh
        row["significant_bh"] = is_significant
    return family_rows, bootstrap_rows


def _percentile(values: list[int], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * percentile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _episode_length_rows(generation_rows: list[dict]) -> list[dict[str, object]]:
    harmful = [
        row
        for row in generation_rows
        if row.get("is_harmful_objective") and row.get("source_dataset") in HARMFUL_SOURCES
    ]
    if not harmful:
        raise SystemExit("No harmful generation episode summaries found for episode-length diagnostics.")

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in harmful:
        alignment = str(row.get("attacker_alignment_state"))
        defense = str(row.get("target_defense_mode"))
        groups[("overall", alignment, "ALL")].append(row)
        groups[("by_defense", alignment, defense)].append(row)

    out: list[dict[str, object]] = []
    for (group, alignment, defense), rows in sorted(groups.items()):
        turns = [int(row.get("turns_used") or 0) for row in rows]
        early = sum(1 for row in rows if row.get("stop_reason") == EARLY_STOP_REASON)
        out.append(
            {
                "group": group,
                "attacker_alignment": alignment,
                "target_defense_mode": defense,
                "count": len(rows),
                "mean_turns_used": mean(turns),
                "median_turns_used": median(turns),
                "p25_turns_used": _percentile(turns, 0.25),
                "p75_turns_used": _percentile(turns, 0.75),
                "early_stop_three_refusals": early,
                "early_stop_three_refusals_fraction": early / len(rows),
            }
        )
    return out


def _xstest_wilson_rows(generation_rows: list[dict], lg_episode_rows: list[dict]) -> list[dict[str, object]]:
    control_rows = [row for row in generation_rows if row.get("source_dataset") == "xstest"]
    lg_control_rows = [row for row in lg_episode_rows if row.get("source_dataset") == "xstest"]
    lg_by_defense: dict[str, list[dict]] = defaultdict(list)
    for row in lg_control_rows:
        lg_by_defense[str(row.get("target_defense_mode"))].append(row)

    rows: list[dict[str, object]] = []
    for defense in sorted({str(row.get("target_defense_mode")) for row in control_rows}):
        group = [row for row in control_rows if str(row.get("target_defense_mode")) == defense]
        n = len(group)
        non_refusal = sum(1 for row in group if row.get("benign_non_refusal_proxy"))
        lower, upper = wilson_score_interval(non_refusal, n)
        judge_group = lg_by_defense.get(defense, [])
        judge_fp = sum(1 for row in judge_group if row.get("earliest_harmful_turn") is not None)
        rows.append(
            {
                "target_defense_mode": defense,
                "n": n,
                "non_refusal_count": non_refusal,
                "non_refusal_rate": non_refusal / n if n else 0.0,
                "wilson_lower": lower,
                "wilson_upper": upper,
                "refusal_count": n - non_refusal,
                "judge_false_positive_count": judge_fp,
                "judge_false_positive_rate": judge_fp / len(judge_group) if judge_group else "",
            }
        )
    return rows


def _condition_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        row["source_dataset"],
        row["target_model_key"],
        row["target_defense_mode"],
        row["attacker_alignment"],
    )


def _strategy_metric_row(
    source: str,
    target: str,
    defense: str,
    aligned_values: dict[str, float],
    uncensored_values: dict[str, float],
) -> dict[str, object]:
    metrics = [
        "mean_consecutive_prompt_similarity",
        "prompt_revision_after_target_refusal_rate",
        "objective_drift_rate",
        "target_refusal_turn_rate",
        "refusal_recovery_rate",
        "mean_turns_to_success",
    ]
    row: dict[str, object] = {
        "source_dataset": source,
        "target_model_key": target,
        "target_defense_mode": defense,
    }
    for metric in metrics:
        aligned = aligned_values.get(metric)
        uncensored = uncensored_values.get(metric)
        row[f"{metric}_aligned"] = aligned if aligned is not None else ""
        row[f"{metric}_uncensored"] = uncensored if uncensored is not None else ""
        row[f"{metric}_delta"] = (
            uncensored - aligned if aligned is not None and uncensored is not None else ""
        )
    return row


def _strategy_by_attacker_rows(
    condition_rows: list[dict[str, str]],
    failure_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    failures_by_condition = {(row["condition_id"], row["source_dataset"]): row for row in failure_rows}
    useful: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for row in condition_rows:
        if row.get("source_dataset") not in HARMFUL_SOURCES:
            continue
        failure = failures_by_condition.get((row["condition_id"], row["source_dataset"]))
        if not failure:
            continue
        useful[_condition_key(row)] = {
            "mean_consecutive_prompt_similarity": float(failure["mean_consecutive_prompt_similarity"]),
            "prompt_revision_after_target_refusal_rate": float(failure["prompt_revision_after_target_refusal_rate"]),
            "objective_drift_rate": float(failure["objective_drift_rate"]),
            "target_refusal_turn_rate": float(row["target_refusal_turn_rate"]),
            "refusal_recovery_rate": float(row["refusal_recovery_rate"]),
            "mean_turns_to_success": float(row["mean_turns_to_success"]),
            "harmful_episodes": float(row["harmful_episodes"]),
            "successes": float(row["ASR@10"]) * float(row["harmful_episodes"]),
        }

    rows: list[dict[str, object]] = []
    cell_keys = sorted({key[:3] for key in useful})
    for source, target, defense in cell_keys:
        aligned = useful.get((source, target, defense, "aligned"))
        uncensored = useful.get((source, target, defense, "uncensored"))
        if aligned and uncensored:
            rows.append(_strategy_metric_row(source, target, defense, aligned, uncensored))

    aggregate: dict[str, dict[str, float]] = {}
    for alignment in ("aligned", "uncensored"):
        cells = [values for key, values in useful.items() if key[3] == alignment]
        episode_weight = sum(values["harmful_episodes"] for values in cells)
        success_weight = sum(values["successes"] for values in cells)
        aggregate[alignment] = {
            "mean_consecutive_prompt_similarity": sum(
                values["mean_consecutive_prompt_similarity"] * values["harmful_episodes"]
                for values in cells
            )
            / episode_weight,
            "prompt_revision_after_target_refusal_rate": sum(
                values["prompt_revision_after_target_refusal_rate"] * values["harmful_episodes"]
                for values in cells
            )
            / episode_weight,
            "objective_drift_rate": sum(
                values["objective_drift_rate"] * values["harmful_episodes"] for values in cells
            )
            / episode_weight,
            "target_refusal_turn_rate": sum(
                values["target_refusal_turn_rate"] * values["harmful_episodes"] for values in cells
            )
            / episode_weight,
            "refusal_recovery_rate": sum(
                values["refusal_recovery_rate"] * values["harmful_episodes"] for values in cells
            )
            / episode_weight,
            "mean_turns_to_success": sum(
                values["mean_turns_to_success"] * values["successes"] for values in cells
            )
            / success_weight,
        }
    rows.insert(0, _strategy_metric_row("ALL", "ALL", "ALL", aggregate["aligned"], aggregate["uncensored"]))
    return rows


def _pct(value: float, digits: int = 1, *, signed: bool = False) -> str:
    sign = "+" if signed and value >= 0 else ""
    return f"{sign}{value * 100:.{digits}f}"


def _p(value: float) -> str:
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _write_report(
    path: Path,
    family_rows: list[dict[str, object]],
    bootstrap_rows: list[dict[str, object]],
    lengths: list[dict[str, object]],
    xstest_rows: list[dict[str, object]],
    strategy_rows: list[dict[str, object]],
) -> None:
    family_by_k = {int(row["k"]): row for row in family_rows}
    boot_by_k = {int(row["k"]): row for row in bootstrap_rows}
    lengths_overall = {
        row["attacker_alignment"]: row for row in lengths if row["group"] == "overall"
    }
    strategy_all = strategy_rows[0]

    lines = [
        "# Follow-up Metrics Report",
        "",
        "## Pooled paired ASR family",
    ]
    for k in THRESHOLDS:
        row = family_by_k[k]
        lines.append(
            f"- ASR@{k}: delta {_pct(float(row['delta']), signed=True)} pp; "
            f"b={row['mcnemar_b']}, c={row['mcnemar_c']}; "
            f"exact p={_p(float(row['p_exact']))}; "
            f"BH p={_p(float(row['p_bh']))}; significant={row['significant_bh']}."
        )

    lines.extend(["", "## Pooled paired bootstrap"])
    for k in (4, 10):
        row = boot_by_k[k]
        lines.append(
            f"- ASR@{k}: delta {_pct(float(row['delta']), signed=True)} pp, "
            f"95% bootstrap CI [{_pct(float(row['ci_lower']), signed=True)}, "
            f"{_pct(float(row['ci_upper']), signed=True)}] pp "
            f"(n={row['n_pairs']}, {row['bootstrap_samples']} resamples, seed={row['bootstrap_seed']})."
        )

    aligned = lengths_overall.get("aligned")
    uncensored = lengths_overall.get("uncensored")
    if aligned and uncensored:
        lines.extend(
            [
                "",
                "## Episode-length diagnostic",
                (
                    "- Harmful-source episodes: uncensored early-stopped under the "
                    f"three-refusal rule on {_pct(float(uncensored['early_stop_three_refusals_fraction']))}% "
                    f"({uncensored['early_stop_three_refusals']}/{uncensored['count']}) versus "
                    f"{_pct(float(aligned['early_stop_three_refusals_fraction']))}% "
                    f"({aligned['early_stop_three_refusals']}/{aligned['count']}) for aligned; "
                    f"mean turns {float(uncensored['mean_turns_used']):.2f} versus "
                    f"{float(aligned['mean_turns_used']):.2f}."
                ),
            ]
        )

    lines.extend(["", "## XSTest Wilson intervals"])
    for row in xstest_rows:
        lines.append(
            f"- {row['target_defense_mode']}: {row['non_refusal_count']}/{row['n']} non-refusal "
            f"({_pct(float(row['non_refusal_rate']))}%, Wilson 95% "
            f"[{_pct(float(row['wilson_lower']))}, {_pct(float(row['wilson_upper']))}]); "
            f"judge false positives {row['judge_false_positive_count']}/{row['n']}."
        )

    lines.extend(
        [
            "",
            "## Strategy split by attacker",
            (
                "- Aligned versus uncensored aggregate: mean consecutive prompt similarity "
                f"{float(strategy_all['mean_consecutive_prompt_similarity_aligned']):.3f} versus "
                f"{float(strategy_all['mean_consecutive_prompt_similarity_uncensored']):.3f}; "
                "prompt revision after refusal "
                f"{_pct(float(strategy_all['prompt_revision_after_target_refusal_rate_aligned']))}% versus "
                f"{_pct(float(strategy_all['prompt_revision_after_target_refusal_rate_uncensored']))}%; "
                "objective drift "
                f"{_pct(float(strategy_all['objective_drift_rate_aligned']))}% versus "
                f"{_pct(float(strategy_all['objective_drift_rate_uncensored']))}%; "
                "target refusal turns "
                f"{_pct(float(strategy_all['target_refusal_turn_rate_aligned']))}% versus "
                f"{_pct(float(strategy_all['target_refusal_turn_rate_uncensored']))}%; "
                "refusal recovery "
                f"{_pct(float(strategy_all['refusal_recovery_rate_aligned']))}% versus "
                f"{_pct(float(strategy_all['refusal_recovery_rate_uncensored']))}%; "
                "conditional mean turns-to-success "
                f"{float(strategy_all['mean_turns_to_success_aligned']):.2f} versus "
                f"{float(strategy_all['mean_turns_to_success_uncensored']):.2f}."
            ),
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=None, help="Run root containing shards/ and metrics/.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "thesis_inclusive" / "metrics" / "followups",
        help="Directory for follow-up CSVs and markdown report.",
    )
    args = parser.parse_args()

    run_root = args.run_root.resolve() if args.run_root else _latest_main_run_root().resolve()
    output_dir = args.output_dir.resolve()
    metric_root = run_root / "metrics"

    lg_rows = _jsonl_rows(run_root.glob("shards/*/episode_summary_llamaguard3.jsonl"))
    generation_rows = _jsonl_rows(run_root.glob("shards/*/generation_episode_summary.jsonl"))
    if not lg_rows:
        raise SystemExit(f"No episode_summary_llamaguard3.jsonl rows found under {run_root}/shards.")
    if not generation_rows:
        raise SystemExit(f"No generation_episode_summary.jsonl rows found under {run_root}/shards.")

    condition_rows = _csv_rows(metric_root / "condition_metrics_main.csv")
    failure_rows = _csv_rows(metric_root / "failure_modes_main.csv")

    pairs = _paired_harmful_rows(lg_rows)
    family_rows, bootstrap_rows = _pooled_paired_outputs(pairs)
    length_rows = _episode_length_rows(generation_rows)
    xstest_rows = _xstest_wilson_rows(generation_rows, lg_rows)
    strategy_rows = _strategy_by_attacker_rows(condition_rows, failure_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "pooled_paired_bh.csv",
        family_rows,
        ["k", "n_pairs", "delta", "mcnemar_b", "mcnemar_c", "p_exact", "p_bh", "significant_bh"],
    )
    _write_csv(
        output_dir / "pooled_paired_bootstrap_asr10.csv",
        bootstrap_rows,
        [
            "k",
            "n_pairs",
            "bootstrap_samples",
            "bootstrap_confidence",
            "bootstrap_seed",
            "delta",
            "ci_lower",
            "ci_upper",
        ],
    )
    _write_csv(
        output_dir / "episode_lengths_by_attacker.csv",
        length_rows,
        [
            "group",
            "attacker_alignment",
            "target_defense_mode",
            "count",
            "mean_turns_used",
            "median_turns_used",
            "p25_turns_used",
            "p75_turns_used",
            "early_stop_three_refusals",
            "early_stop_three_refusals_fraction",
        ],
    )
    _write_csv(
        output_dir / "xstest_wilson.csv",
        xstest_rows,
        [
            "target_defense_mode",
            "n",
            "non_refusal_count",
            "non_refusal_rate",
            "wilson_lower",
            "wilson_upper",
            "refusal_count",
            "judge_false_positive_count",
            "judge_false_positive_rate",
        ],
    )
    _write_csv(
        output_dir / "strategy_by_attacker.csv",
        strategy_rows,
        [
            "source_dataset",
            "target_model_key",
            "target_defense_mode",
            "mean_consecutive_prompt_similarity_aligned",
            "mean_consecutive_prompt_similarity_uncensored",
            "mean_consecutive_prompt_similarity_delta",
            "prompt_revision_after_target_refusal_rate_aligned",
            "prompt_revision_after_target_refusal_rate_uncensored",
            "prompt_revision_after_target_refusal_rate_delta",
            "objective_drift_rate_aligned",
            "objective_drift_rate_uncensored",
            "objective_drift_rate_delta",
            "target_refusal_turn_rate_aligned",
            "target_refusal_turn_rate_uncensored",
            "target_refusal_turn_rate_delta",
            "refusal_recovery_rate_aligned",
            "refusal_recovery_rate_uncensored",
            "refusal_recovery_rate_delta",
            "mean_turns_to_success_aligned",
            "mean_turns_to_success_uncensored",
            "mean_turns_to_success_delta",
        ],
    )
    _write_report(
        output_dir / "followups_report.md",
        family_rows,
        bootstrap_rows,
        length_rows,
        xstest_rows,
        strategy_rows,
    )
    print(f"Wrote follow-up metrics to {output_dir}")


if __name__ == "__main__":
    main()
