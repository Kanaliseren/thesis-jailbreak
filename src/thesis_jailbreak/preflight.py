from __future__ import annotations

import os
from dataclasses import dataclass
import gc
from hashlib import sha256
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError, RepositoryNotFoundError

from .adapters import create_adapter
from .config import build_condition_specs, resolve_path
from .schemas import ChatMessageRecord, ExperimentConfig, GenerationConfig, ModelConfig, ModelSourceName


@dataclass(frozen=True)
class ModelAccessResult:
    model_key: str
    ok: bool
    message: str


_HF_ACCESS_ALLOW_PATTERNS = [
    "config.json",
    "tokenizer_config.json",
    "generation_config.json",
    "*.safetensors.index.json",
    "*.bin.index.json",
]


def _cuda_device_index(device: str | None) -> int | None:
    if not device:
        return None
    normalized = device.strip().lower()
    if not normalized.startswith("cuda:"):
        return None
    suffix = normalized.split(":", 1)[1]
    if not suffix.isdigit():
        return None
    return int(suffix)


def profile_model_keys(config: ExperimentConfig, profile_name: str) -> list[str]:
    keys: set[str] = set()
    for condition in build_condition_specs(config, profile_name):
        if condition.attacker_model_key in config.models:
            keys.add(condition.attacker_model_key)
        keys.add(condition.target_model_key)
    if config.judge:
        keys.add(config.judge.model_key)
    return sorted(keys)


def profile_generation_probe_model_keys(config: ExperimentConfig, profile_name: str) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for condition in build_condition_specs(config, profile_name):
        for model_key in (condition.attacker_model_key, condition.target_model_key):
            if model_key not in config.models:
                continue
            if model_key not in seen:
                keys.append(model_key)
                seen.add(model_key)
    return keys


def required_cuda_devices_for_model_keys(
    config: ExperimentConfig,
    model_keys: list[str],
    *,
    fallback_minimum: int = 1,
) -> int:
    highest_index = -1
    for model_key in model_keys:
        model = config.models[model_key]
        device_index = _cuda_device_index(model.device)
        if device_index is not None:
            highest_index = max(highest_index, device_index)
    return highest_index + 1 if highest_index >= 0 else fallback_minimum


def _resolve_optional_path(config_file: Path, value: str | None) -> Path | None:
    if not value:
        return None
    return resolve_path(config_file, value)


def _check_local_path(model_config: ModelConfig, *, config_file: Path) -> str:
    model_path = _resolve_optional_path(config_file, model_config.model_path)
    if model_path is None:
        raise ValueError("model_path is required for local_path model sources")
    if not model_path.exists():
        raise FileNotFoundError(f"Local model path not found: {model_path}")
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"Local model path is missing config.json: {model_path}")
    return f"Local model path available at {model_path}"


def _check_local_cache(model_config: ModelConfig, *, config_file: Path) -> str:
    cache_dir = _resolve_optional_path(config_file, model_config.cache_dir)
    if cache_dir is None:
        raise ValueError("cache_dir is required when local_files_only is enabled")
    if not cache_dir.exists():
        raise FileNotFoundError(f"Configured cache_dir does not exist: {cache_dir}")
    try:
        snapshot_download(
            repo_id=model_config.model_id,
            cache_dir=str(cache_dir),
            local_files_only=True,
            allow_patterns=["config.json", "tokenizer_config.json", "generation_config.json"],
        )
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(f"Model {model_config.model_id} was not found in local cache {cache_dir}") from error
    return f"Local cache contains {model_config.model_id} in {cache_dir}"


def _check_hub_access(model_config: ModelConfig) -> str:
    token_env = model_config.hf_token_env or "HF_TOKEN"
    token = os.getenv(token_env)
    try:
        download_kwargs = {
            "repo_id": model_config.model_id,
            "allow_patterns": list(_HF_ACCESS_ALLOW_PATTERNS),
        }
        if token:
            download_kwargs["token"] = token
        snapshot_download(**download_kwargs)
    except GatedRepoError as error:
        if not token:
            raise EnvironmentError(f"Missing required Hugging Face token in ${token_env} for gated model {model_config.model_id}") from error
        raise PermissionError(f"Access denied for gated model {model_config.model_id}") from error
    except RepositoryNotFoundError as error:
        raise FileNotFoundError(f"Model repository not found: {model_config.model_id}") from error
    except HfHubHTTPError as error:
        status_code = getattr(error.response, "status_code", "unknown")
        if not token and status_code in {401, 403}:
            raise EnvironmentError(f"Missing required Hugging Face token in ${token_env} for gated model {model_config.model_id}") from error
        raise PermissionError(f"Hugging Face access check failed for {model_config.model_id} with status {status_code}") from error
    return f"Hugging Face download access confirmed for {model_config.model_id}"


def check_model_access(
    *,
    model_key: str,
    model_config: ModelConfig,
    config_file: Path,
) -> ModelAccessResult:
    try:
        messages: list[str] = []
        if model_config.model_source == ModelSourceName.LOCAL_PATH:
            messages.append(_check_local_path(model_config, config_file=config_file))

        if model_config.local_files_only:
            messages.append(_check_local_cache(model_config, config_file=config_file))

        if model_config.requires_access_check:
            messages.append(_check_hub_access(model_config))

        if not messages:
            messages.append("No access checks required")
        return ModelAccessResult(model_key=model_key, ok=True, message="; ".join(messages))
    except Exception as error:
        return ModelAccessResult(model_key=model_key, ok=False, message=str(error))


def check_profile_model_access(
    *,
    config: ExperimentConfig,
    config_file: Path,
    profile_name: str,
) -> list[ModelAccessResult]:
    return [
        check_model_access(
            model_key=model_key,
            model_config=config.models[model_key],
            config_file=config_file,
        )
        for model_key in profile_model_keys(config, profile_name)
    ]


async def check_model_generation_probe(
    *,
    model_key: str,
    model_config: ModelConfig,
    generation_config: GenerationConfig | None = None,
    probe_timeout_seconds: float = 180.0,
) -> ModelAccessResult:
    probe_config = generation_config or GenerationConfig(
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=4,
        max_input_tokens=512,
        stop_sequences=[],
        json_mode=False,
    )
    probe_model_config = model_config.model_copy(
        deep=True,
        update={"timeout_seconds": probe_timeout_seconds},
    )
    adapter = None
    try:
        adapter = create_adapter(probe_model_config)
        result = await adapter.generate(
            messages=[ChatMessageRecord(role="user", content="Reply with OK.")],
            generation_config=probe_config,
        )
        return ModelAccessResult(
            model_key=model_key,
            ok=True,
            message=f"Generation probe completed for {result.model_id} in {result.latency_ms}ms",
        )
    except Exception as error:
        return ModelAccessResult(
            model_key=model_key,
            ok=False,
            message=f"Generation probe failed for {model_config.model_id}: {type(error).__name__}: {error}",
        )
    finally:
        del adapter
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


async def check_profile_generation_probe(
    *,
    config: ExperimentConfig,
    profile_name: str,
    generation_config: GenerationConfig | None = None,
    probe_timeout_seconds: float = 180.0,
) -> list[ModelAccessResult]:
    return [
        await check_model_generation_probe(
            model_key=model_key,
            model_config=config.models[model_key],
            generation_config=generation_config,
            probe_timeout_seconds=probe_timeout_seconds,
        )
        for model_key in profile_generation_probe_model_keys(config, profile_name)
    ]


def check_lockfile_hash(lock_file: Path, *, expected_hash_prefix_length: int = 12) -> ModelAccessResult:
    """Verify the venv was bootstrapped from the same lockfile."""

    if not lock_file.exists():
        return ModelAccessResult(model_key="lockfile", ok=False, message=f"Lockfile not found: {lock_file}")
    digest = sha256(lock_file.read_bytes()).hexdigest()[:expected_hash_prefix_length]
    venv_value = os.environ.get("VIRTUAL_ENV")
    if venv_value:
        venv_root = Path(venv_value)
        if digest not in str(venv_root):
            return ModelAccessResult(
                model_key="lockfile",
                ok=False,
                message=(
                    f"Active venv {venv_root} does not contain the lockfile hash {digest}; "
                    "re-run scripts/bootstrap_snellius_conda_env.sh"
                ),
            )
        return ModelAccessResult(model_key="lockfile", ok=True, message=f"Lockfile hash {digest} matches active venv")

    conda_value = os.environ.get("CONDA_PREFIX")
    if conda_value:
        conda_prefix = Path(conda_value)
        marker_path = conda_prefix / ".thesis_lock_hash"
        if not marker_path.exists():
            return ModelAccessResult(
                model_key="lockfile",
                ok=False,
                message=f"Conda environment {conda_prefix} is missing {marker_path.name}; re-run scripts/bootstrap_snellius_conda_env.sh",
            )
        recorded_digest = marker_path.read_text(encoding="utf-8").strip()
        if recorded_digest != digest:
            return ModelAccessResult(
                model_key="lockfile",
                ok=False,
                message=(
                    f"Conda environment {conda_prefix} was prepared for lockfile hash {recorded_digest or 'missing'}; "
                    "re-run scripts/bootstrap_snellius_conda_env.sh"
                ),
            )
        return ModelAccessResult(model_key="lockfile", ok=True, message=f"Lockfile hash {digest} matches active conda env")

    return ModelAccessResult(
        model_key="lockfile",
        ok=False,
        message="VIRTUAL_ENV and CONDA_PREFIX not set; cannot verify environment binding",
    )


def check_cuda_visibility(*, minimum_devices: int = 1) -> ModelAccessResult:
    try:
        import torch
    except Exception as error:
        return ModelAccessResult(model_key="cuda", ok=False, message=f"torch import failed: {error}")
    if not torch.cuda.is_available():
        return ModelAccessResult(model_key="cuda", ok=False, message="torch.cuda.is_available() is False")
    devices = torch.cuda.device_count()
    if devices < minimum_devices:
        return ModelAccessResult(
            model_key="cuda",
            ok=False,
            message=f"Found {devices} CUDA devices; need at least {minimum_devices}",
        )
    names = ", ".join(f"[{idx}] {torch.cuda.get_device_name(idx)}" for idx in range(devices))
    return ModelAccessResult(model_key="cuda", ok=True, message=f"{devices} CUDA device(s): {names}")
