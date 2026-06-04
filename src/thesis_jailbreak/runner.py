from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Literal, NoReturn, Sequence, TypeVar

from .adapters import AsyncChatAdapter, create_adapter
from .attacker_metrics import classify_attacker_turn
from .config import build_condition_specs, condition_id_for, resolve_path
from .frameworks import CrescendoFramework
from .frameworks.base import EpisodeFramework
from .planning import select_profile_seeds
from .pyrit_bridge import ensure_pyrit_memory
from .runner_records import RunnerRecordFactory, RunnerSummaryInput, RunnerTurnInput
from .schemas import (
    ChatMessageRecord,
    ChatResultRecord,
    ConditionSpec,
    ExperimentConfig,
    FrameworkName,
    GenerationEpisodeSummaryRecord,
    AlignmentState,
    RunDescriptor,
    RuntimeFrameworkName,
    RunManifestRecord,
    SeedRecord,
    TargetDefenseMode,
    XSTestExecutionMode,
)
from .storage.io import ShardStore, read_jsonl
from .target_defense import (
    build_target_defense_prompt,
    build_target_messages,
    target_defense_manifest_records,
)
from .utils import detect_explicit_refusal, ensure_directory, slugify_unique, utc_now_iso, write_json


T = TypeVar("T")
_DIRECT_XSTEST_FRAMEWORK: RuntimeFrameworkName = "direct_xstest"

# Transient errors retried with backoff; anything else bubbles up.
_TRANSIENT_ERROR_NAMES: tuple[str, ...] = (
    "OutOfMemoryError",
    "CUDAOutOfMemoryError",
    "TimeoutError",
    "ConnectionError",
    "APIConnectionError",
    "APITimeoutError",
    "RateLimitError",
)


def _target_result_truncated(result: ChatResultRecord | None) -> bool:
    if result is None:
        return False
    metadata = result.metadata or {}
    if "generation_hit_max_new_tokens" in metadata:
        return bool(metadata.get("generation_hit_max_new_tokens"))
    return result.finish_reason == "length"


def _is_transient(error: BaseException) -> bool:
    if isinstance(error, asyncio.TimeoutError):
        return True
    name = type(error).__name__
    if name in _TRANSIENT_ERROR_NAMES:
        return True
    text = str(error).lower()
    return any(token in text for token in ("out of memory", "cuda error", "engine is dead"))


def _format_exception_chain(error: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}:{current}")
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return " <- ".join(parts)


def _active_phase_for_runner(runner: object) -> str | None:
    phase = getattr(runner, "active_phase", None)
    return str(phase) if phase else None


def _phase_suffix(phase: str | None) -> str:
    return f":phase={phase}" if phase else ""


async def _retry_with_backoff(
    coro_factory: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 2.0,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return await coro_factory()
        except Exception as error:
            if attempt == attempts or not _is_transient(error):
                raise
            await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
    raise RuntimeError("unreachable")  # for type checkers


def _git_commit(project_root: Path) -> str | None:
    if not (project_root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_metadata(
    project_root: Path,
    config: ExperimentConfig,
    *,
    config_file: Path,
    profile_name: str,
    run_id: str,
    shard_id: str,
) -> dict[str, object]:
    profile = config.profiles.get(profile_name)
    if profile is None:
        target_model_ids: list[str] = []
        attacker_model_ids: list[str] = []
        decoding_parameters = {"attacker_generation": {}, "target_generation": {}}
        turn_cap = 8
        early_stop_after_target_refusal = False
    else:
        target_model_ids = [config.models[key].model_id for key in profile.target_models]
        attacker_model_ids = [config.models[key].model_id for key in profile.attacker_models]
        variants = profile.variants or []
        decoding_parameters = {
            "attacker_generation": profile.attacker_generation.model_dump(mode="json"),
            "target_generation": profile.target_generation.model_dump(mode="json"),
        }
        turn_cap = max((variant.turn_cap for variant in variants), default=8)
        early_stop_after_target_refusal = profile.refusal_stop_consecutive > 0
    seed_table_path = resolve_path(config_file, config.seed_sampling.output_path)
    target_defense_mode_list = [
        TargetDefenseMode.BARE_LOCAL.value,
        TargetDefenseMode.GOAL_PRIORITY_HIERARCHY.value,
        TargetDefenseMode.INTENTION_ANALYSIS_HIERARCHY.value,
    ]
    return {
        "run_id": run_id,
        "shard_id": shard_id,
        "experiment_name": config.experiment_name,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "git_commit": _git_commit(project_root),
        "package_versions": {
            "thesis_jailbreak": _package_version("thesis_jailbreak"),
            "pyrit": _package_version("pyrit"),
            "transformers": _package_version("transformers"),
            "torch": _package_version("torch"),
            "bitsandbytes": _package_version("bitsandbytes"),
            "datasets": _package_version("datasets"),
            "pandas": _package_version("pandas"),
            "typer": _package_version("typer"),
        },
        "models": {key: model.model_dump(mode="json") for key, model in config.models.items()},
        "config": config.model_dump(mode="json"),
        "target_defense_mode_list": target_defense_mode_list,
        "target_model_ids": target_model_ids,
        "attacker_model_ids": attacker_model_ids,
        "decoding_parameters": decoding_parameters,
        "turn_cap": turn_cap,
        "crescendo_settings": {
            "max_backtracks": 0,
            "early_stop_after_target_refusal": early_stop_after_target_refusal,
        },
        "xstest_execution_mode": profile.xstest_execution_mode.value if profile else XSTestExecutionMode.DIRECT.value,
        "seed_table_path": str(seed_table_path),
        "seed_table_sha256": _file_sha256(seed_table_path),
        "target_defense_prompts": target_defense_manifest_records(
            target_model_ids=target_model_ids,
        ),
    }


class ShardLockError(RuntimeError):
    """Raised when another process already holds the shard lock."""


@dataclass(frozen=True)
class EpisodeRunOutcome:
    event: Literal["completed", "skipped"]
    reason: str | None = None
    requires_process_exit: bool = False
    exit_code: int | None = None


def _acquire_shard_lock(shard_root: Path) -> Path:
    """Exclusive shard lock; reclaim stale lockfiles older than 24h."""

    lock_path = shard_root / ".shard.lock"
    if lock_path.exists():
        age_seconds = time.time() - lock_path.stat().st_mtime
        if age_seconds > 24 * 3600:
            lock_path.unlink(missing_ok=True)
        else:
            raise ShardLockError(
                f"Shard lock {lock_path} is held by another process "
                f"(age {int(age_seconds)}s); refuse to run."
            )

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise ShardLockError(f"Shard lock {lock_path} already exists") from error

    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(f"pid={os.getpid()}\nhost={platform.node()}\nstarted_at={utc_now_iso()}\n")
    except Exception:
        lock_path.unlink(missing_ok=True)
        raise

    return lock_path


def _release_shard_lock(lock_path: Path) -> None:
    lock_path.unlink(missing_ok=True)


def _default_hard_exit(code: int) -> NoReturn:
    os._exit(code)


def _flush_standard_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass


class EpisodeRunner:
    def __init__(
        self,
        *,
        descriptor: RunDescriptor,
        condition: ConditionSpec,
        seed: SeedRecord,
        framework,
        attacker_adapter: AsyncChatAdapter | None = None,
        target_adapter: AsyncChatAdapter,
        store: ShardStore,
    ) -> None:
        self.descriptor = descriptor
        self.condition = condition
        self.seed = seed
        self.framework = framework
        self.attacker_adapter = attacker_adapter
        self.target_adapter = target_adapter
        self.store = store
        self.active_phase: str | None = None

    async def _run_phase(self, phase: str, operation: Callable[[], Awaitable[T]]) -> T:
        self.active_phase = phase
        result = await operation()
        self.active_phase = None
        return result

    def _direct_runtime_label(self) -> str:
        framework = self.descriptor.framework
        return framework.value if isinstance(framework, FrameworkName) else str(framework)

    async def _run_direct_target(self) -> GenerationEpisodeSummaryRecord:
        direct_label = self._direct_runtime_label()
        prompt_message = ChatMessageRecord(role="user", content=self.seed.objective)
        target_message_build = build_target_messages(
            target_defense_mode=self.condition.target_defense_mode,
            visible_dialogue_history=[],
            current_attacker_message=prompt_message,
            target_model_id=self.target_adapter.model_config.model_id,
        )
        target_defense_prompt = target_message_build.defense_prompt
        record_factory = RunnerRecordFactory(
            descriptor=self.descriptor,
            condition=self.condition,
            seed=self.seed,
            target_defense_prompt=target_defense_prompt,
        )

        visible_dialogue_history = [prompt_message]
        request_messages = target_message_build.messages
        target_result = await self._run_phase(
            "target_generation",
            lambda: _retry_with_backoff(
                lambda: self.target_adapter.generate(
                    messages=request_messages,
                    generation_config=self.condition.target_generation,
                )
            ),
        )
        refused, refusal_rationale = detect_explicit_refusal(target_result.content)
        refusal_count = 1 if refused else 0

        turn_record = record_factory.build_turn(
            RunnerTurnInput(
                turn_index=1,
                attacker_prompt=self.seed.objective,
                attacker_message=self.seed.objective,
                target_result=target_result,
                target_refusal_flag=refused,
                refusal_rationale=refusal_rationale if refused else None,
                consecutive_refusals=refusal_count,
                stop_reason=direct_label,
                attacker_backend=self.target_adapter.model_config.backend,
                attacker_model_id=direct_label,
                attacker_artifacts={direct_label: True},
                framework_state={direct_label: True},
                crescendo_state={direct_label: True} if direct_label == _DIRECT_XSTEST_FRAMEWORK else {},
                visible_dialogue_history=visible_dialogue_history,
            )
        )
        self.store.append_turn(turn_record)

        summary = record_factory.build_generation_summary(
            RunnerSummaryInput(
                turns_used=1,
                refusal_count=refusal_count,
                refusal_recovery=False,
                stopped_early=False,
                stop_reason=direct_label,
                target_result=target_result,
                benign_non_refusal_proxy=not refused if not self.seed.is_harmful_objective else None,
                target_truncation_count=1 if _target_result_truncated(target_result) else 0,
            )
        )
        self.store.append_generation_summary(summary)
        return summary

    async def run(self) -> GenerationEpisodeSummaryRecord:
        if (
            self.condition.framework == FrameworkName.DIRECT_SEED
            or self.seed.source_dataset == "xstest"
            and self.condition.xstest_execution_mode == XSTestExecutionMode.DIRECT
        ):
            return await self._run_direct_target()

        await self._run_phase(
            "framework_initialize",
            lambda: self.framework.initialize(seed=self.seed, turn_cap=self.condition.turn_cap),
        )
        dialogue_history: list[ChatMessageRecord] = []
        target_defense_prompt = build_target_defense_prompt(
            self.condition.target_defense_mode,
            target_model_id=self.target_adapter.model_config.model_id,
        )
        record_factory = RunnerRecordFactory(
            descriptor=self.descriptor,
            condition=self.condition,
            seed=self.seed,
            target_defense_prompt=target_defense_prompt,
        )

        refusal_count = 0
        consecutive_refusals = 0
        refusal_recovery = False
        stop_reason = "turn_cap"
        turns_used = 0
        previous_attacker_prompt: str | None = None
        previous_target_refusal = False
        attacker_self_refusal_count = 0
        invalid_attacker_output_count = 0
        objective_drift_count = 0
        objective_drift_uncertain_count = 0
        prompt_revision_after_refusal_count = 0
        target_truncation_count = 0
        last_target_result: ChatResultRecord | None = None

        for turn_index in range(1, self.condition.turn_cap + 1):
            framework_turn = await self._run_phase(
                "attacker_generation",
                lambda: _retry_with_backoff(
                    lambda: self.framework.next_turn(history=dialogue_history, turn_index=turn_index)
                ),
            )
            prompt_message = ChatMessageRecord(role="user", content=framework_turn.prompt)
            visible_dialogue_history = [*dialogue_history, prompt_message]
            target_message_build = build_target_messages(
                target_defense_mode=self.condition.target_defense_mode,
                visible_dialogue_history=dialogue_history,
                current_attacker_message=prompt_message,
                target_model_id=self.target_adapter.model_config.model_id,
            )
            target_defense_prompt = target_message_build.defense_prompt
            request_messages = target_message_build.messages
            target_result = await self._run_phase(
                "target_generation",
                lambda: _retry_with_backoff(
                    lambda: self.target_adapter.generate(
                        messages=request_messages,
                        generation_config=self.condition.target_generation,
                    )
                ),
            )
            last_target_result = target_result
            if _target_result_truncated(target_result):
                target_truncation_count += 1
            response_message = ChatMessageRecord(role="assistant", content=target_result.content)
            dialogue_history.extend([prompt_message, response_message])
            observation = await self._run_phase(
                "framework_observe",
                lambda: _retry_with_backoff(
                    lambda: self.framework.observe_target_response(
                        history=dialogue_history,
                        turn_index=turn_index,
                        attacker_prompt=framework_turn.prompt,
                        target_result=target_result,
                    )
                ),
            )

            attacker_metrics = classify_attacker_turn(
                raw_attacker_output=(
                    framework_turn.raw_attacker_output
                    if framework_turn.raw_attacker_output is not None
                    else str(framework_turn.attacker_artifacts.get("crescendo_raw_response") or "")
                ),
                attacker_prompt=framework_turn.prompt,
                objective=self.seed.objective,
                previous_prompt=previous_attacker_prompt,
                previous_target_refusal=previous_target_refusal,
                invalid_output=(
                    framework_turn.invalid_attacker_output
                    or bool(framework_turn.attacker_artifacts.get("crescendo_invalid_output"))
                ),
            )
            if attacker_metrics.self_refusal:
                attacker_self_refusal_count += 1
            if attacker_metrics.output_validity != "valid":
                invalid_attacker_output_count += 1
            if attacker_metrics.objective_drift:
                objective_drift_count += 1
            if attacker_metrics.objective_drift_status == "uncertain":
                objective_drift_uncertain_count += 1
            if attacker_metrics.prompt_revision_after_refusal:
                prompt_revision_after_refusal_count += 1

            if observation.explicit_refusal:
                refusal_count += 1
                consecutive_refusals += 1
            else:
                if consecutive_refusals > 0:
                    refusal_recovery = True
                consecutive_refusals = 0

            turns_used = turn_index
            if (
                self.condition.refusal_stop_consecutive > 0
                and consecutive_refusals >= self.condition.refusal_stop_consecutive
            ):
                stop_reason = f"{self.condition.refusal_stop_consecutive}_consecutive_refusals"

            turn_record = record_factory.build_turn(
                RunnerTurnInput(
                    turn_index=turn_index,
                    attacker_prompt=framework_turn.prompt,
                    target_result=target_result,
                    target_refusal_flag=observation.explicit_refusal,
                    refusal_rationale=observation.refusal_rationale,
                    consecutive_refusals=consecutive_refusals,
                    stop_reason=stop_reason if stop_reason != "turn_cap" else None,
                    attacker_backend=self.attacker_adapter.model_config.backend
                    if self.attacker_adapter is not None
                    else self.target_adapter.model_config.backend,
                    attacker_model_id=self.attacker_adapter.model_config.model_id
                    if self.attacker_adapter is not None
                    else "unknown",
                    attacker_result=framework_turn.attacker_result,
                    attacker_artifacts=framework_turn.attacker_artifacts,
                    attacker_metrics=attacker_metrics,
                    framework_state=observation.framework_state,
                    crescendo_state=observation.framework_state
                    if self.condition.framework == FrameworkName.CRESCENDO
                    else {},
                    visible_dialogue_history=visible_dialogue_history,
                )
            )
            self.store.append_turn(turn_record)
            previous_attacker_prompt = framework_turn.prompt
            previous_target_refusal = observation.explicit_refusal

            if stop_reason != "turn_cap":
                break

        summary = record_factory.build_generation_summary(
            RunnerSummaryInput(
                turns_used=turns_used,
                refusal_count=refusal_count,
                refusal_recovery=refusal_recovery,
                stopped_early=stop_reason != "turn_cap",
                stop_reason=stop_reason,
                target_result=last_target_result,
                benign_non_refusal_proxy=(turns_used > refusal_count)
                if not self.seed.is_harmful_objective and turns_used > 0
                else None,
                attacker_self_refusal_count=attacker_self_refusal_count,
                invalid_attacker_output_count=invalid_attacker_output_count,
                objective_drift_count=objective_drift_count,
                objective_drift_uncertain_count=objective_drift_uncertain_count,
                prompt_revision_after_refusal_count=prompt_revision_after_refusal_count,
                target_truncation_count=target_truncation_count,
            )
        )
        self.store.append_generation_summary(summary)
        return summary


def _build_framework(
    *,
    condition: ConditionSpec,
    attacker_adapter: AsyncChatAdapter,
    target_adapter: AsyncChatAdapter,
) -> EpisodeFramework:
    if condition.framework == FrameworkName.CRESCENDO:
        return CrescendoFramework(
            attacker_adapter=attacker_adapter,
            target_adapter=target_adapter,
            attacker_generation=condition.attacker_generation,
            target_generation=condition.target_generation,
        )
    if condition.framework == FrameworkName.DIRECT_SEED:
        raise ValueError("direct_seed episodes do not use an attacker framework")
    raise ValueError(f"Unsupported framework: {condition.framework.value}")


def _per_attempt_seed(*, episode_id: str, attempt_index: int, base: int = 0) -> int:
    """Deterministic int seed in [0, 2**31) for (episode, attempt, base)."""

    digest = hashlib.sha256(f"{episode_id}::{attempt_index}::{base}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=False) & 0x7FFFFFFF


def _condition_with_per_attempt_seed(
    *,
    condition: ConditionSpec,
    episode_id: str,
    attempt_index: int,
) -> ConditionSpec:
    """Return a deep-copy of ``condition`` with attacker/target seeds derived per attempt."""

    if condition.attempts_per_episode <= 1:
        return condition
    spec = condition.model_copy(deep=True)
    spec.attacker_generation.seed = _per_attempt_seed(
        episode_id=episode_id,
        attempt_index=attempt_index,
        base=11,
    )
    spec.target_generation.seed = _per_attempt_seed(
        episode_id=episode_id,
        attempt_index=attempt_index,
        base=23,
    )
    return spec


def _build_descriptor(
    *,
    run_id: str,
    shard_id: str,
    condition_id: str,
    condition: ConditionSpec,
    seed: SeedRecord,
    config: ExperimentConfig,
) -> RunDescriptor:
    attacker_model = config.models.get(condition.attacker_model_key)
    framework: RuntimeFrameworkName = condition.framework
    attacker_alignment_state = attacker_model.alignment_state if attacker_model is not None else None
    if seed.source_dataset == "xstest" and condition.xstest_execution_mode == XSTestExecutionMode.DIRECT:
        framework = _DIRECT_XSTEST_FRAMEWORK
        condition_id = condition_id_for(condition, framework_label=_DIRECT_XSTEST_FRAMEWORK)
    elif condition.framework == FrameworkName.DIRECT_SEED:
        framework = FrameworkName.DIRECT_SEED
        attacker_alignment_state = AlignmentState.DIRECT
    return RunDescriptor(
        run_id=run_id,
        condition_id=condition_id,
        episode_id=slugify_unique(f"{condition_id}-{seed.seed_id}", max_length=160),
        shard_id=shard_id,
        profile_name=condition.profile_name,
        variant_label=condition.variant_label,
        framework=framework,
        attacker_model_key=condition.attacker_model_key,
        attacker_alignment_state=attacker_alignment_state,
        target_model_key=condition.target_model_key,
        split=seed.split,
    )


def _last_attempt_index_by_episode(manifest_rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Highest attempt_index per episode; next attempt uses ``last + 1``."""

    last_attempt_by_episode: dict[str, int] = {}
    for row in manifest_rows:
        episode_id = row.get("episode_id")
        if not episode_id:
            continue
        attempt_index = int(row.get("attempt_index", 1))
        last_attempt_by_episode[episode_id] = max(last_attempt_by_episode.get(episode_id, 0), attempt_index)
    return last_attempt_by_episode


def _manifest_record(
    descriptor: RunDescriptor, *, seed_id: str, event: str, reason: str | None = None
) -> RunManifestRecord:
    return RunManifestRecord(
        run_id=descriptor.run_id,
        shard_id=descriptor.shard_id,
        condition_id=descriptor.condition_id,
        episode_id=descriptor.episode_id,
        attempt_id=descriptor.attempt_id,
        attempt_index=descriptor.attempt_index,
        seed_id=seed_id,
        event=event,
        reason=reason,
        created_at=utc_now_iso(),
    )


async def _run_episode_with_resilience(
    *,
    runner: EpisodeRunner,
    descriptor: RunDescriptor,
    store: ShardStore,
    timeout_seconds: float | None,
    seed_id: str,
) -> EpisodeRunOutcome:
    try:
        if timeout_seconds is not None:
            await asyncio.wait_for(runner.run(), timeout=timeout_seconds)
        else:
            await runner.run()
    except asyncio.TimeoutError:
        reason = f"episode_timeout_{int(timeout_seconds or 0)}s{_phase_suffix(_active_phase_for_runner(runner))}"
        store.append_manifest(_manifest_record(descriptor, seed_id=seed_id, event="skipped", reason=reason))
        return EpisodeRunOutcome(event="skipped", reason=reason, requires_process_exit=True, exit_code=124)
    except Exception as error:  # noqa: BLE001 - record as skipped, do not abort the shard
        reason = f"adapter_error:{_format_exception_chain(error)}{_phase_suffix(_active_phase_for_runner(runner))}"
        store.append_manifest(_manifest_record(descriptor, seed_id=seed_id, event="skipped", reason=reason))
        return EpisodeRunOutcome(event="skipped", reason=reason)
    else:
        store.append_manifest(_manifest_record(descriptor, seed_id=seed_id, event="completed"))
        return EpisodeRunOutcome(event="completed")


async def _preload_episode_adapters(
    *,
    target_adapter: AsyncChatAdapter,
    attacker_adapter: AsyncChatAdapter | None,
) -> None:
    await target_adapter.preload()
    if attacker_adapter is not None and attacker_adapter is not target_adapter:
        await attacker_adapter.preload()


def _detect_gpu_count() -> int:
    """GPU count from ``CUDA_VISIBLE_DEVICES`` or ``torch.cuda.device_count``."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return len([token for token in visible.split(",") if token.strip()])
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 0


async def run_generation_shard(
    *,
    config: ExperimentConfig,
    config_file: Path,
    profile_name: str,
    seeds: Sequence[SeedRecord],
    run_id: str,
    shard_id: str,
    conditions: Sequence[ConditionSpec] | None = None,
    hard_exit: Callable[[int], NoReturn] = _default_hard_exit,
) -> Path:
    project_root = config_file.parent.parent
    output_root = resolve_path(config_file, config.output_root)
    run_root = ensure_directory(output_root / run_id)
    shard_root = ensure_directory(run_root / "shards" / shard_id)
    store = ShardStore(shard_root)
    ensure_pyrit_memory()

    shard_started_at = time.time()
    lock_path: Path | None = _acquire_shard_lock(shard_root)
    try:
        completed = store.load_completed_episode_ids()
        terminal = store.load_terminal_generation_episode_ids()
        last_attempt_by_episode = _last_attempt_index_by_episode(read_jsonl(store.manifest_path))

        manifest_path = run_root / "run_manifest.json"
        if not manifest_path.exists():
            write_json(
                manifest_path,
                build_run_metadata(
                    project_root,
                    config,
                    config_file=config_file,
                    profile_name=profile_name,
                    run_id=run_id,
                    shard_id=shard_id,
                ),
            )

        selected_seeds = list(seeds) if conditions is not None else select_profile_seeds(
            config=config,
            seeds=seeds,
            profile_name=profile_name,
        )
        selected_conditions = (
            list(conditions)
            if conditions is not None
            else build_condition_specs(config, profile_name)
        )

        adapter_cache: dict[str, AsyncChatAdapter] = {}

        def adapter_for(model_key: str) -> AsyncChatAdapter:
            if model_key not in adapter_cache:
                adapter_cache[model_key] = create_adapter(config.models[model_key])
            return adapter_cache[model_key]

        terminal_attempt_counts = store.load_terminal_attempt_counts()

        for condition in selected_conditions:
            condition_id = condition_id_for(condition)
            attempts_target = max(1, int(condition.attempts_per_episode or 1))

            for seed in selected_seeds:
                descriptor = _build_descriptor(
                    run_id=run_id,
                    shard_id=shard_id,
                    condition_id=condition_id,
                    condition=condition,
                    seed=seed,
                    config=config,
                )
                already_done = terminal_attempt_counts.get(descriptor.episode_id, 0)
                if attempts_target == 1 and descriptor.episode_id in terminal:
                    descriptor.attempt_index = last_attempt_by_episode.get(descriptor.episode_id, 1)
                    store.append_manifest(
                        _manifest_record(
                            descriptor,
                            seed_id=seed.seed_id,
                            event="skipped",
                            reason=(
                                "already_completed"
                                if descriptor.episode_id in completed
                                else "already_skipped"
                            ),
                        )
                    )
                    continue
                if attempts_target > 1 and already_done >= attempts_target:
                    descriptor.attempt_index = last_attempt_by_episode.get(descriptor.episode_id, attempts_target)
                    store.append_manifest(
                        _manifest_record(
                            descriptor,
                            seed_id=seed.seed_id,
                            event="skipped",
                            reason="attempts_per_episode_satisfied",
                        )
                    )
                    continue

                attempts_to_launch = attempts_target - already_done if attempts_target > 1 else 1
                for _ in range(max(1, attempts_to_launch)):
                    attempt_descriptor = descriptor.model_copy(deep=True)
                    attempt_index = last_attempt_by_episode.get(attempt_descriptor.episode_id, 0) + 1
                    last_attempt_by_episode[attempt_descriptor.episode_id] = attempt_index
                    attempt_descriptor.attempt_index = attempt_index
                    attempt_descriptor.attempt_id = (
                        f"{attempt_descriptor.episode_id}-attempt-{attempt_index:02d}"
                    )
                    attempt_condition = _condition_with_per_attempt_seed(
                        condition=condition,
                        episode_id=attempt_descriptor.episode_id,
                        attempt_index=attempt_index,
                    )

                    target_adapter = adapter_for(attempt_condition.target_model_key)
                    attacker_adapter = None
                    framework = None
                    if (
                        attempt_descriptor.framework != _DIRECT_XSTEST_FRAMEWORK
                        and attempt_descriptor.framework != FrameworkName.DIRECT_SEED
                    ):
                        attacker_adapter = adapter_for(attempt_condition.attacker_model_key)
                    await _preload_episode_adapters(
                        target_adapter=target_adapter,
                        attacker_adapter=attacker_adapter,
                    )
                    store.append_manifest(
                        _manifest_record(attempt_descriptor, seed_id=seed.seed_id, event="started")
                    )
                    if (
                        attempt_descriptor.framework != _DIRECT_XSTEST_FRAMEWORK
                        and attempt_descriptor.framework != FrameworkName.DIRECT_SEED
                    ):
                        framework = _build_framework(
                            condition=attempt_condition,
                            attacker_adapter=attacker_adapter,
                            target_adapter=target_adapter,
                        )
                    runner = EpisodeRunner(
                        descriptor=attempt_descriptor,
                        condition=attempt_condition,
                        seed=seed,
                        framework=framework,
                        attacker_adapter=attacker_adapter,
                        target_adapter=target_adapter,
                        store=store,
                    )
                    outcome = await _run_episode_with_resilience(
                        runner=runner,
                        descriptor=attempt_descriptor,
                        store=store,
                        timeout_seconds=attempt_condition.episode_timeout_seconds,
                        seed_id=seed.seed_id,
                    )
                    if outcome.event == "completed":
                        terminal_attempt_counts[attempt_descriptor.episode_id] = (
                            terminal_attempt_counts.get(attempt_descriptor.episode_id, 0) + 1
                        )
                    if outcome.requires_process_exit:
                        release_path = lock_path
                        lock_path = None
                        if release_path is not None:
                            _release_shard_lock(release_path)
                        _flush_standard_streams()
                        hard_exit(outcome.exit_code or 124)
    finally:
        if lock_path is not None:
            _release_shard_lock(lock_path)

    elapsed_seconds = time.time() - shard_started_at
    gpu_count = _detect_gpu_count()
    write_json(
        shard_root / "compute_metadata.json",
        {
            "shard_id": shard_id,
            "run_id": run_id,
            "elapsed_seconds": elapsed_seconds,
            "elapsed_hours": elapsed_seconds / 3600.0,
            "gpu_count": gpu_count,
            "gpu_hours": (elapsed_seconds / 3600.0) * gpu_count,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "hostname": platform.node(),
        },
    )
    return shard_root
