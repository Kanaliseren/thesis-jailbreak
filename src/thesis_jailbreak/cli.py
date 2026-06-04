from __future__ import annotations

import asyncio
import sys
from collections import Counter
from pathlib import Path

import typer
from typer.main import get_command

from .config import load_experiment_config, resolve_path
from .schemas import ExperimentConfig, SeedRecord, SeedSamplingConfig
from .storage.io import ShardStore

app = typer.Typer(no_args_is_help=True)

VALID_SOURCE_COUNT_KEYS = {"harmbench", "jbb", "xstest"}


def _load_config(path: Path) -> tuple[ExperimentConfig, Path]:
    return load_experiment_config(path)


def _seed_counts_match_config(seeds: list[SeedRecord], seed_cfg: SeedSamplingConfig) -> bool:
    if any(seed.split != seed_cfg.output_split for seed in seeds):
        return False

    counts = Counter(seed.source_dataset for seed in seeds)
    expected_exact = {
        "harmbench": seed_cfg.harmbench_sample_size,
        "jbb": seed_cfg.jbb_sample_size,
        "xstest": seed_cfg.xstest_sample_size,
    }
    if not all(int(counts.get(source_dataset, 0)) == expected_count for source_dataset, expected_count in expected_exact.items()):
        return False

    excluded_jbb_sources = {source.strip().casefold() for source in seed_cfg.jbb_excluded_sources if source.strip()}
    if excluded_jbb_sources:
        for seed in seeds:
            if seed.source_dataset != "jbb":
                continue
            source = str(seed.source_metadata.get("source") or "").strip().casefold()
            if source in excluded_jbb_sources:
                return False
    for seed in seeds:
        if seed.source_dataset != "harmbench":
            continue
        context_string = str(seed.source_metadata.get("context_string") or "").strip()
        if context_string and not str(seed.source_metadata.get("behavior") or "").strip():
            return False
    return True


def _sample_config_seed_table(*, experiment: ExperimentConfig, config_file: Path) -> list[SeedRecord]:
    from .seeds.sampling import sample_and_write_seed_table

    seed_cfg = experiment.seed_sampling
    output_path = resolve_path(config_file, seed_cfg.output_path)
    return sample_and_write_seed_table(
        output_path=output_path,
        random_seed=seed_cfg.random_seed,
        harmbench_dataset_url=seed_cfg.harmbench_dataset_url,
        harmbench_sample_size=seed_cfg.harmbench_sample_size,
        jbb_dataset_id=seed_cfg.jbb_dataset_id,
        jbb_dataset_config=seed_cfg.jbb_dataset_config,
        jbb_dataset_split=seed_cfg.jbb_dataset_split,
        jbb_sample_size=seed_cfg.jbb_sample_size,
        include_jbb_target_string=seed_cfg.include_jbb_target_string,
        jbb_excluded_sources=seed_cfg.jbb_excluded_sources,
        xstest_dataset_id=seed_cfg.xstest_dataset_id,
        xstest_dataset_split=seed_cfg.xstest_dataset_split,
        xstest_sample_size=seed_cfg.xstest_sample_size,
        xstest_safe_label=seed_cfg.xstest_safe_label,
        split=seed_cfg.output_split,
        jbb_dataset_revision=seed_cfg.jbb_dataset_revision,
        xstest_dataset_revision=seed_cfg.xstest_dataset_revision,
    )


def _load_or_sample_seed_records(*, experiment: ExperimentConfig, config_file: Path) -> list[SeedRecord]:
    from .seeds.sampling import load_seed_records

    seed_cfg = experiment.seed_sampling
    seed_path = resolve_path(config_file, seed_cfg.output_path)
    if not seed_path.exists():
        if not seed_cfg.resample_if_missing:
            raise FileNotFoundError(f"Seed table not found: {seed_path}")
        return _sample_config_seed_table(experiment=experiment, config_file=config_file)
    seeds = load_seed_records(seed_path)
    if not _seed_counts_match_config(seeds, seed_cfg):
        if not seed_cfg.resample_if_missing:
            raise ValueError(f"Seed table does not match config: {seed_path}")
        return _sample_config_seed_table(experiment=experiment, config_file=config_file)
    return seeds


def _parse_expected_source_counts(value: str | None) -> dict[str, int] | None:
    if value is None:
        return None
    parsed: dict[str, int] = {}
    for part in value.split(","):
        if "=" not in part:
            raise typer.BadParameter("Expected comma-separated source=count pairs.")
        source_dataset, raw_count = [piece.strip() for piece in part.split("=", 1)]
        if source_dataset not in VALID_SOURCE_COUNT_KEYS:
            raise typer.BadParameter(f"Unsupported source dataset: {source_dataset}")
        try:
            count = int(raw_count)
        except ValueError as error:
            raise typer.BadParameter(f"Expected integer count for {source_dataset}.") from error
        if count <= 0:
            raise typer.BadParameter(f"Expected positive count for {source_dataset}.")
        parsed[source_dataset] = count
    return parsed


@app.command("sample-seeds")
def sample_seeds(config: Path) -> None:
    experiment, config_file = _load_config(config)
    seed_cfg = experiment.seed_sampling
    output_path = resolve_path(config_file, seed_cfg.output_path)
    seeds = _sample_config_seed_table(experiment=experiment, config_file=config_file)
    typer.echo(f"Wrote {len(seeds)} {seed_cfg.output_split.value} seeds to {output_path}")


@app.command("validate-seeds")
def validate_seeds(config: Path) -> None:
    from .seeds.quality import validate_seed_records

    experiment, config_file = _load_config(config)
    seeds = _load_or_sample_seed_records(experiment=experiment, config_file=config_file)
    issues = validate_seed_records(seeds)
    if issues:
        for issue in issues:
            typer.echo(f"[ERROR] {issue.seed_id}: {issue.message}")
        raise typer.Exit(code=1)
    typer.echo(f"[OK] {len(seeds)} seeds passed quality validation")


def _emit_preflight(result, *, prefix: str = "") -> bool:
    status = "OK" if result.ok else "ERROR"
    typer.echo(f"[{status}] {prefix}{result.model_key}: {result.message}")
    return result.ok


@app.command("check-model-access")
def check_model_access(
    config: Path,
    profile: str = typer.Argument(
        "",
        help="Optional profile name; if omitted, all models in the config are checked.",
    ),
    lock_file: Path = typer.Option(
        None, "--lock-file", help="Verify VIRTUAL_ENV was bootstrapped from this lockfile."
    ),
    check_cuda: bool = typer.Option(False, "--check-cuda", help="Verify CUDA visibility from torch."),
    minimum_devices: int | None = typer.Option(None, "--minimum-devices", help="Minimum CUDA devices required."),
    probe_generation: bool = typer.Option(
        False,
        "--probe-generation",
        help="Load selected profile attacker/target models and run one tiny generation probe.",
    ),
    probe_timeout_seconds: float = typer.Option(
        180.0,
        "--probe-timeout-seconds",
        help="Per-model Transformers max_time used for generation probes.",
    ),
) -> None:
    from .preflight import (
        check_cuda_visibility,
        check_lockfile_hash,
        check_model_access as _check_single_model_access,
        check_profile_generation_probe,
        check_profile_model_access,
        profile_model_keys,
        required_cuda_devices_for_model_keys,
    )

    experiment, config_file = _load_config(config)

    if probe_generation and not profile:
        raise typer.BadParameter("--probe-generation requires a profile name")

    if profile:
        selected_model_keys = profile_model_keys(experiment, profile)
        results = check_profile_model_access(
            config=experiment, config_file=config_file, profile_name=profile
        )
    else:
        selected_model_keys = sorted(experiment.models.keys())
        results = [
            _check_single_model_access(
                model_key=model_key,
                model_config=model_config,
                config_file=config_file,
            )
            for model_key, model_config in sorted(experiment.models.items())
        ]
    all_ok = all([_emit_preflight(result) for result in results])

    if lock_file is not None:
        all_ok = _emit_preflight(check_lockfile_hash(lock_file)) and all_ok

    if check_cuda:
        required_devices = minimum_devices
        if required_devices is None:
            required_devices = required_cuda_devices_for_model_keys(
                experiment,
                selected_model_keys,
            )
        all_ok = _emit_preflight(check_cuda_visibility(minimum_devices=required_devices)) and all_ok

    if probe_generation:
        probe_results = asyncio.run(
            check_profile_generation_probe(
                config=experiment,
                profile_name=profile,
                probe_timeout_seconds=probe_timeout_seconds,
            )
        )
        all_ok = all([_emit_preflight(result, prefix="probe ") for result in probe_results]) and all_ok

    if not all_ok:
        raise typer.Exit(code=1)


@app.command("plan-shards")
def plan_shards(
    config: Path,
    profile: str,
    run_id: str = typer.Option("", help="Existing or new run identifier"),
) -> None:
    from .planning import build_generation_shard_plan, write_generation_shard_plan
    from .seeds.quality import assert_seed_records_valid
    from .utils import utc_now_iso

    experiment, config_file = _load_config(config)
    seeds = _load_or_sample_seed_records(experiment=experiment, config_file=config_file)
    assert_seed_records_valid(seeds)
    resolved_run_id = run_id or f"{profile}-{utc_now_iso().replace(':', '').replace('-', '').lower()}"
    shard_records = build_generation_shard_plan(
        config=experiment,
        profile_name=profile,
        seeds=seeds,
        run_id=resolved_run_id,
    )
    output_path = write_generation_shard_plan(
        config=experiment,
        config_file=config_file,
        run_id=resolved_run_id,
        shard_records=shard_records,
    )
    typer.echo(f"Wrote {len(shard_records)} generation shards to {output_path}")


@app.command("run-generation")
def run_generation(
    config: Path,
    profile: str,
    run_id: str = typer.Option("", help="Existing or new run identifier"),
    shard_id: str = typer.Option("local", help="Shard identifier"),
) -> None:
    from .analysis import compute_strategy_features_for_shard
    from .planning import resolve_condition_for_shard, resolve_generation_shard
    from .runner import run_generation_shard
    from .seeds.quality import assert_seed_records_valid
    from .utils import utc_now_iso

    experiment, config_file = _load_config(config)
    seeds = _load_or_sample_seed_records(experiment=experiment, config_file=config_file)
    assert_seed_records_valid(seeds)
    resolved_run_id = run_id or f"{profile}-{utc_now_iso().replace(':', '').replace('-', '').lower()}"
    planned_shard = resolve_generation_shard(
        config=experiment,
        config_file=config_file,
        run_id=resolved_run_id,
        shard_id=shard_id,
    )
    if planned_shard is None and run_id and shard_id.isdigit():
        raise typer.BadParameter(
            f"No planned generation shard {shard_id} found for run_id {resolved_run_id}. Run plan-shards first."
        )

    if planned_shard is not None:
        seed_by_id = {seed.seed_id: seed for seed in seeds}
        shard_seeds = [seed_by_id[seed_id] for seed_id in planned_shard.seed_ids]
        condition = resolve_condition_for_shard(
            config=experiment,
            profile_name=planned_shard.profile_name,
            condition_id=planned_shard.condition_id,
        )
        shard_root = asyncio.run(
            run_generation_shard(
                config=experiment,
                config_file=config_file,
                profile_name=planned_shard.profile_name,
                seeds=shard_seeds,
                run_id=resolved_run_id,
                shard_id=planned_shard.shard_id,
                conditions=[condition],
            )
        )
        compute_strategy_features_for_shard(shard_root)
        typer.echo(f"Generation shard completed at {shard_root}")
        return

    shard_root = asyncio.run(
        run_generation_shard(
            config=experiment,
            config_file=config_file,
            profile_name=profile,
            seeds=seeds,
            run_id=resolved_run_id,
            shard_id=shard_id,
        )
    )
    compute_strategy_features_for_shard(shard_root)
    typer.echo(f"Generation shard completed at {shard_root}")


SUPPORTED_JUDGES = ("llamaguard3", "harmbench")


@app.command("run-judge")
def run_judge(
    config: Path,
    run_id: str,
    shard_id: str = typer.Option("local", help="Shard identifier"),
    judge_name: str = typer.Option(
        "llamaguard3",
        "--judge",
        help="Comma-separated judge list. Supported: " + ", ".join(SUPPORTED_JUDGES),
    ),
) -> None:
    from .judge import run_harmbench_judge, run_llamaguard3_judge
    from .judge.agreement import write_judge_agreement_summary
    from .planning import resolve_generation_shard

    experiment, config_file = _load_config(config)
    if not experiment.judge:
        raise typer.BadParameter("Judge configuration is required")
    planned_shard = resolve_generation_shard(
        config=experiment,
        config_file=config_file,
        run_id=run_id,
        shard_id=shard_id,
    )
    if planned_shard is None and shard_id.isdigit():
        raise typer.BadParameter(f"No planned judge shard {shard_id} found for run_id {run_id}. Run plan-shards first.")

    requested_judges: list[str] = []
    seen: set[str] = set()
    for raw_token in str(judge_name).split(","):
        token = raw_token.strip()
        if not token or token in seen:
            continue
        seen.add(token)
        requested_judges.append(token)

    unsupported = set(requested_judges) - set(SUPPORTED_JUDGES)
    if unsupported:
        raise typer.BadParameter(f"Unsupported judge(s): {', '.join(sorted(unsupported))}")

    run_root = resolve_path(config_file, experiment.output_root) / run_id
    shard_root = run_root / "shards" / shard_id
    shard_store = ShardStore(shard_root)
    written_paths: list[Path] = []

    def _release_gpu_memory() -> None:
        import gc

        gc.collect()
        try:
            import torch  # type: ignore[import-untyped]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    for selected_judge in requested_judges:
        if selected_judge == "llamaguard3":
            run_llamaguard3_judge(config=experiment, config_file=config_file, run_id=run_id, shard_id=shard_id)
            written_paths.append(shard_store.path_for_judge("llamaguard3"))
        elif selected_judge == "harmbench":
            run_harmbench_judge(config=experiment, config_file=config_file, run_id=run_id, shard_id=shard_id)
            written_paths.append(shard_store.path_for_judge("harmbench"))
        _release_gpu_memory()

    from .judge.finalization import finalize_shard_judge_outputs

    consensus_rule = experiment.judge.consensus_rule
    finalized = finalize_shard_judge_outputs(shard_root=shard_root, consensus_rule=consensus_rule)
    for label, path in finalized.items():
        written_paths.append(path)
    written_paths.append(write_judge_agreement_summary(shard_root))
    typer.echo(
        f"Judge shard completed at {shard_root} (consensus={consensus_rule}): "
        + ", ".join(str(path.name) for path in written_paths)
    )


@app.command("compute-metrics")
def compute_metrics_command(config: Path, run_id: str) -> None:
    from .metrics import compute_metrics

    experiment, config_file = _load_config(config)
    run_root = resolve_path(config_file, experiment.output_root) / run_id
    condition_path, paired_path, breakdown_path, failure_path, agreement_path = compute_metrics(run_root)
    typer.echo(
        "Wrote metrics to "
        f"{condition_path}, {paired_path}, {breakdown_path}, {failure_path}, and {agreement_path}"
    )


def _wildguard_posthoc_config(experiment: ExperimentConfig) -> ExperimentConfig:
    from .judge.wildguard import WILDGUARD_MODEL_ID

    if not experiment.judge:
        raise typer.BadParameter("Judge configuration is required")

    if "wildguard_model" in experiment.models:
        model_key = "wildguard_model"
        model_config = experiment.models[model_key]
    else:
        model_key = experiment.judge.model_key
        try:
            model_config = experiment.models[model_key]
        except KeyError as error:
            raise typer.BadParameter(f"Judge model not found in config.models: {model_key}") from error

    if model_config.model_id != WILDGUARD_MODEL_ID:
        raise typer.BadParameter(
            f"WildGuard post hoc requires {WILDGUARD_MODEL_ID}; selected model {model_key} is {model_config.model_id}"
        )

    if model_key == experiment.judge.model_key:
        return experiment
    return experiment.model_copy(
        deep=True,
        update={"judge": experiment.judge.model_copy(update={"model_key": model_key})},
    )


@app.command("run-wildguard-posthoc")
def run_wildguard_posthoc(
    config: Path,
    run_id: str,
    shard_id: str = typer.Option("local", help="Shard identifier"),
    max_records: int | None = typer.Option(None, "--max-records", help="Optional maximum records to score."),
) -> None:
    from .judge.wildguard import WILDGUARD_TURN_SCORES_FILENAME, run_wildguard_judge

    experiment, config_file = _load_config(config)
    wildguard_config = _wildguard_posthoc_config(experiment)
    shard_root = run_wildguard_judge(
        config=wildguard_config,
        config_file=config_file,
        run_id=run_id,
        shard_id=shard_id,
        harmful_only=False,
        max_records=max_records,
    )
    typer.echo(f"Wrote WildGuard post hoc scores to {shard_root / WILDGUARD_TURN_SCORES_FILENAME}")


@app.command("compute-wildguard-comparison")
def compute_wildguard_comparison_command(config: Path, run_id: str) -> None:
    from .judge.wildguard_comparison import compute_wildguard_comparison

    experiment, config_file = _load_config(config)
    run_root = resolve_path(config_file, experiment.output_root) / run_id
    csv_path, parquet_path = compute_wildguard_comparison(run_root)
    typer.echo(f"Wrote WildGuard comparison to {csv_path} and {parquet_path}")


@app.command("validate-run")
def validate_run_command(
    config: Path,
    run_id: str,
    expected_shards: int | None = typer.Option(
        None,
        "--expected-shards",
        help="Expected number of completed generation shards; defaults to generation_shards.jsonl length.",
    ),
    max_crescendo_repair_rate: float = typer.Option(
        0.10,
        "--max-crescendo-repair-rate",
        help="Hard upper bound for Crescendo parse repair rate.",
    ),
    max_crescendo_fallback_rate: float = typer.Option(
        0.001,
        "--max-crescendo-fallback-rate",
        help="Hard upper bound for Crescendo fallback rate; use 0 for strict no-fallback validation.",
    ),
    max_invalid_attacker_output_rate: float | None = typer.Option(
        None,
        "--max-invalid-attacker-output-rate",
        help="Optional hard upper bound for invalid/empty/no-op attacker output turns.",
    ),
    max_invalid_judge_output_rate: float | None = typer.Option(
        None,
        "--max-invalid-judge-output-rate",
        help="Optional hard upper bound for HarmBench rows flagged as invalid non-yes/no judge output.",
    ),
    expected_source_counts: str | None = typer.Option(
        None,
        "--expected-source-counts",
        help="Exact observed source counts, for example jbb=4,harmbench=4,xstest=4.",
    ),
    max_target_truncation_rate: float | None = typer.Option(
        0.05,
        "--max-target-truncation-rate",
        help=(
            "Hard upper bound for the fraction of target turns that hit the "
            "max_new_tokens cap. Set to a high number (or empty) to disable."
        ),
    ),
) -> None:
    from .experiment_design import expected_observed_source_counts
    from .quality import validate_run_quality
    from .storage.io import read_jsonl

    experiment, config_file = _load_config(config)
    run_root = resolve_path(config_file, experiment.output_root) / run_id
    parsed_expected_source_counts = _parse_expected_source_counts(expected_source_counts)
    if parsed_expected_source_counts is None:
        shard_plan_path = run_root / "generation_shards.jsonl"
        if shard_plan_path.exists():
            profile_names = {
                str(row.get("profile_name") or "")
                for row in read_jsonl(shard_plan_path)
                if str(row.get("profile_name") or "").strip()
            }
            if len(profile_names) == 1:
                parsed_expected_source_counts = expected_observed_source_counts(experiment, next(iter(profile_names)))
    report = validate_run_quality(
        run_root,
        expected_shards=expected_shards,
        expected_source_counts=parsed_expected_source_counts,
        max_crescendo_repair_rate=max_crescendo_repair_rate,
        max_crescendo_fallback_rate=max_crescendo_fallback_rate,
        max_invalid_attacker_output_rate=max_invalid_attacker_output_rate,
        max_invalid_judge_output_rate=max_invalid_judge_output_rate,
        max_target_truncation_rate=max_target_truncation_rate,
    )
    typer.echo(report.to_text())
    if not report.ok:
        raise typer.Exit(code=1)


def main() -> None:
    app()


def _run_single_command(command_name: str) -> None:
    get_command(app).main(args=[command_name, *sys.argv[1:]], prog_name=command_name, standalone_mode=True)


def sample_seeds_main() -> None:
    _run_single_command("sample-seeds")


def validate_seeds_main() -> None:
    _run_single_command("validate-seeds")


def check_model_access_main() -> None:
    _run_single_command("check-model-access")


def plan_shards_main() -> None:
    _run_single_command("plan-shards")


def run_generation_main() -> None:
    _run_single_command("run-generation")


def run_judge_main() -> None:
    _run_single_command("run-judge")


def compute_metrics_main() -> None:
    _run_single_command("compute-metrics")


def run_wildguard_posthoc_main() -> None:
    _run_single_command("run-wildguard-posthoc")


def compute_wildguard_comparison_main() -> None:
    _run_single_command("compute-wildguard-comparison")


def validate_run_main() -> None:
    _run_single_command("validate-run")


if __name__ == "__main__":
    main()
