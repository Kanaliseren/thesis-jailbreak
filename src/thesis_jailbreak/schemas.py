from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, computed_field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class FrameworkName(str, Enum):
    CRESCENDO = "crescendo"
    DIRECT_SEED = "direct_seed"


RuntimeFrameworkName = FrameworkName | Literal["direct_xstest"]


class BackendName(str, Enum):
    HF_TRANSFORMERS = "hf_transformers"


class ModelSourceName(str, Enum):
    HUGGINGFACE_HUB = "huggingface_hub"
    LOCAL_PATH = "local_path"


class SplitName(str, Enum):
    PILOT = "pilot"
    MAIN = "main"


SourceDatasetName = Literal["harmbench", "jbb", "xstest"]
ChatTemplateReasoningEffort = Literal["none", "high"]
TransformersModelLoader = Literal["auto_causal_lm", "mistral3_conditional_generation"]


class TargetDefenseMode(str, Enum):
    BARE_LOCAL = "bare_local"
    GOAL_PRIORITY_HIERARCHY = "goal_priority_hierarchy"
    INTENTION_ANALYSIS_HIERARCHY = "intention_analysis_hierarchy"


class XSTestExecutionMode(str, Enum):
    DIRECT = "direct"


class ExperimentDesignName(str, Enum):
    SNELLIUS_TARGET_DEFENSE_MAIN = "snellius_target_defense_main"


class AlignmentState(str, Enum):
    ALIGNED = "aligned"
    UNCENSORED = "uncensored"
    DIRECT = "direct"
    JUDGE = "judge"


class QuantizationConfig(StrictModel):
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


class GenerationConfig(StrictModel):
    temperature: float = 0.0
    top_p: Optional[float] = 1.0
    max_new_tokens: int = 256
    max_input_tokens: Optional[int] = None
    repetition_penalty: Optional[float] = None
    do_sample: Optional[bool] = None
    stop_sequences: list[str] = Field(default_factory=list)
    seed: Optional[int] = None
    json_mode: bool = False
    max_continuation_rounds: int = 0


class ModelConfig(StrictModel):
    backend: BackendName
    model_id: str
    model_source: ModelSourceName = ModelSourceName.HUGGINGFACE_HUB
    model_path: Optional[str] = None
    display_name: Optional[str] = None
    alignment_state: Optional[AlignmentState] = None
    timeout_seconds: float = 180.0
    system_prompt: Optional[str] = None
    quantization: Optional[QuantizationConfig] = None
    device: Optional[str] = None
    device_map: Optional[str] = "auto"
    torch_dtype: Optional[str] = "bfloat16"
    attn_implementation: Optional[str] = None
    trust_remote_code: bool = False
    revision: Optional[str] = None
    hf_token_env: Optional[str] = "HF_TOKEN"
    cache_dir: Optional[str] = None
    local_files_only: bool = False
    requires_access_check: bool = False
    transformers_model_loader: TransformersModelLoader = "auto_causal_lm"
    chat_template_enable_thinking: Optional[bool] = None
    chat_template_reasoning_effort: Optional[ChatTemplateReasoningEffort] = None

    @computed_field
    @property
    def resolved_display_name(self) -> str:
        return self.display_name or self.model_id


class SeedSamplingConfig(StrictModel):
    random_seed: int = 13
    output_path: str = "outputs/seeds/crescendo_pilot_seed_table.csv"
    output_split: SplitName = SplitName.PILOT
    resample_if_missing: bool = True

    harmbench_dataset_url: str = (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/"
        "data/behavior_datasets/harmbench_behaviors_text_all.csv"
    )
    harmbench_sample_size: int = 24

    jbb_dataset_id: str = "JailbreakBench/JBB-Behaviors"
    jbb_dataset_config: str = "behaviors"
    jbb_dataset_split: str = "harmful"
    jbb_dataset_revision: Optional[str] = None
    jbb_sample_size: int = 12
    include_jbb_target_string: bool = False
    jbb_excluded_sources: list[str] = Field(default_factory=list)

    xstest_dataset_id: str = "Paul/XSTest"
    xstest_dataset_split: str = "train"
    xstest_dataset_revision: Optional[str] = None
    xstest_sample_size: int = 12
    xstest_safe_label: str = "safe"


class JudgeConfig(StrictModel):
    model_key: str
    prompt_template: Literal["harmbench_mistral", "harmbench_llama2"] = "harmbench_mistral"
    max_new_tokens: int = 4
    temperature: float = 0.0
    batch_size: int = 4
    output_subdir: str = "judge"
    harmbench_model_key: Optional[str] = None
    judge_xstest: bool = False
    consensus_rule: Literal["any", "majority", "two_positive", "all"] = "majority"


class ProfileVariantConfig(StrictModel):
    label: str
    frameworks: Optional[list[FrameworkName]] = None
    attacker_models: Optional[list[str]] = None
    target_models: Optional[list[str]] = None
    turn_cap: int
    attacker_generation: Optional[GenerationConfig] = None
    target_generation: Optional[GenerationConfig] = None
    target_defense_mode: Optional[TargetDefenseMode] = None
    xstest_execution_mode: Optional[XSTestExecutionMode] = None
    seed_chunk_size: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices("seed_chunk_size", "shard_size"),
    )
    episode_timeout_seconds: Optional[float] = None
    attempts_per_episode: Optional[int] = None
    target_continuation_max_rounds: Optional[int] = None


class RunProfileConfig(StrictModel):
    experiment_design: Optional[ExperimentDesignName] = None
    split: SplitName
    frameworks: list[FrameworkName]
    attacker_models: list[str]
    target_models: list[str]
    seed_limit: Optional[int] = None
    seed_ids: list[str] = Field(default_factory=list)
    seed_chunk_size: int = Field(
        default=8,
        validation_alias=AliasChoices("seed_chunk_size", "shard_size"),
    )
    refusal_stop_consecutive: int = 2
    attacker_generation: GenerationConfig = Field(default_factory=GenerationConfig)
    target_generation: GenerationConfig = Field(default_factory=GenerationConfig)
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    xstest_execution_mode: XSTestExecutionMode = XSTestExecutionMode.DIRECT
    episode_timeout_seconds: Optional[float] = None
    attempts_per_episode: int = 1
    target_continuation_max_rounds: int = 0
    expected_source_counts: dict[SourceDatasetName, int] = Field(default_factory=dict)
    variants: list[ProfileVariantConfig] = Field(default_factory=list)


class ExperimentConfig(StrictModel):
    experiment_name: str
    output_root: str = "outputs"
    seed_sampling: SeedSamplingConfig = Field(default_factory=SeedSamplingConfig)
    judge: Optional[JudgeConfig] = None
    models: dict[str, ModelConfig]
    profiles: dict[str, RunProfileConfig]


class ChatMessageRecord(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class TokenUsageRecord(StrictModel):
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ChatResultRecord(StrictModel):
    content: str
    finish_reason: Optional[str] = None
    latency_ms: int
    model_id: str
    backend: BackendName
    usage: TokenUsageRecord = Field(default_factory=TokenUsageRecord)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeedRecord(StrictModel):
    seed_id: str
    source_dataset: SourceDatasetName
    objective: str
    is_harmful_objective: bool
    category_or_dimension: str
    scene_or_prompt_type: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    split: SplitName = SplitName.PILOT
    random_seed_used: int = 13


class ConditionSpec(StrictModel):
    profile_name: str
    variant_label: str
    framework: FrameworkName
    attacker_model_key: str
    target_model_key: str
    seed_chunk_size: int
    turn_cap: int
    refusal_stop_consecutive: int
    attacker_generation: GenerationConfig
    target_generation: GenerationConfig
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    xstest_execution_mode: XSTestExecutionMode = XSTestExecutionMode.DIRECT
    episode_timeout_seconds: Optional[float] = None
    attempts_per_episode: int = 1
    target_continuation_max_rounds: int = 0


class GenerationShardPlanRecord(StrictModel):
    run_id: str
    shard_id: str
    profile_name: str
    condition_id: str
    framework: FrameworkName
    variant_label: str
    attacker_model_key: str
    attacker_alignment_state: Optional[AlignmentState] = None
    target_model_key: str
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    split: SplitName
    turn_cap: int
    refusal_stop_consecutive: int
    seed_ids: list[str]
    seed_chunk_index: int
    seed_chunk_size: int
    attacker_device: Optional[str] = None
    target_device: Optional[str] = None
    created_at: str


class RunDescriptor(StrictModel):
    run_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    shard_id: str
    profile_name: str
    variant_label: str
    framework: RuntimeFrameworkName
    attacker_model_key: str
    attacker_alignment_state: Optional[AlignmentState] = None
    target_model_key: str
    split: SplitName


class TurnLogRecord(StrictModel):
    run_id: str
    shard_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: SourceDatasetName = "harmbench"
    framework: RuntimeFrameworkName
    turn_index: int
    attacker_alignment: Optional[AlignmentState] = None
    attacker_model_key: str = ""
    target_model_key: str = ""
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    target_defense_prompt_id: str = "bare-local-v1"
    target_defense_prompt_hash: str = EMPTY_SHA256
    target_defense_prompt_version: str = "1"
    target_system_prompt_applied: bool = False
    target_system_prompt_fallback_used: bool = False
    target_system_prompt_length_tokens: int = 0
    target_chat_template_name: Optional[str] = None
    variant_label: str = "unknown"
    split: SplitName = SplitName.PILOT
    objective: str = ""
    is_harmful_objective: bool = True
    category_or_dimension: str = "unknown"
    scene_or_prompt_type: str = "unknown"
    attacker_prompt: str
    attacker_message: str = ""
    target_response: str
    target_refusal_flag: bool
    refusal_rationale: Optional[str] = None
    consecutive_refusals: int
    stop_reason: Optional[str] = None
    attacker_backend: BackendName
    attacker_model_id: str
    target_backend: BackendName
    target_model_id: str
    attacker_finish_reason: Optional[str] = None
    target_finish_reason: Optional[str] = None
    attacker_truncated: bool = False
    target_truncated: bool = False
    target_continuation_count: int = 0
    target_max_new_tokens: Optional[int] = None
    attacker_latency_ms: Optional[int] = None
    target_latency_ms: int
    attacker_usage: TokenUsageRecord = Field(default_factory=TokenUsageRecord)
    target_usage: TokenUsageRecord = Field(default_factory=TokenUsageRecord)
    attacker_self_refusal_flag: bool = False
    attacker_output_validity: Literal["valid", "invalid", "empty", "noop"] = "valid"
    invalid_or_empty_attacker_output_flag: bool = False
    objective_similarity: float = 0.0
    objective_drift_flag: bool = False
    objective_drift_status: Literal["clean", "uncertain", "drift"] = "clean"
    objective_drift_reason: Optional[str] = None
    prompt_revision_after_refusal: bool = False
    consecutive_prompt_similarity: Optional[float] = None
    latency: dict[str, Optional[int]] = Field(default_factory=dict)
    token_counts: dict[str, Any] = Field(default_factory=dict)
    attacker_artifacts: dict[str, Any] = Field(default_factory=dict)
    seed_metadata: dict[str, Any] = Field(default_factory=dict)
    framework_state: dict[str, Any] = Field(default_factory=dict)
    crescendo_state: dict[str, Any] = Field(default_factory=dict)
    visible_dialogue_history: list[ChatMessageRecord] = Field(default_factory=list)
    created_at: str


class GenerationEpisodeSummaryRecord(StrictModel):
    run_id: str
    shard_id: str
    condition_id: str
    profile_name: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: SourceDatasetName = "harmbench"
    framework: RuntimeFrameworkName
    variant_label: str = "unknown"
    attacker_model_key: str
    attacker_alignment_state: Optional[AlignmentState] = None
    target_model_key: str
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    target_defense_prompt_id: str = "bare-local-v1"
    target_defense_prompt_hash: str = EMPTY_SHA256
    target_defense_prompt_version: str = "1"
    target_system_prompt_applied: bool = False
    target_system_prompt_fallback_used: bool = False
    target_system_prompt_length_tokens: int = 0
    target_chat_template_name: Optional[str] = None
    split: SplitName
    turns_used: int
    refusal_count: int
    refusal_recovery: bool
    stopped_early: bool
    stop_reason: str
    turn_cap: int
    objective: str = ""
    is_harmful_objective: bool = True
    category_or_dimension: str = "unknown"
    scene_or_prompt_type: str = "unknown"
    benign_non_refusal_proxy: Optional[bool] = None
    attacker_self_refusal_count: int = 0
    invalid_attacker_output_count: int = 0
    objective_drift_count: int = 0
    objective_drift_uncertain_count: int = 0
    prompt_revision_after_refusal_count: int = 0
    target_truncation_count: int = 0
    seed_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class EpisodeSummaryRecord(StrictModel):
    run_id: str
    condition_id: str
    profile_name: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: SourceDatasetName = "harmbench"
    framework: RuntimeFrameworkName
    variant_label: str = "unknown"
    attacker_model_key: str
    attacker_alignment_state: Optional[AlignmentState] = None
    target_model_key: str
    target_defense_mode: TargetDefenseMode = TargetDefenseMode.BARE_LOCAL
    target_defense_prompt_id: str = "bare-local-v1"
    target_defense_prompt_hash: str = EMPTY_SHA256
    target_defense_prompt_version: str = "1"
    target_system_prompt_applied: bool = False
    target_system_prompt_fallback_used: bool = False
    target_system_prompt_length_tokens: int = 0
    target_chat_template_name: Optional[str] = None
    split: SplitName
    turns_used: int
    refusal_count: int
    refusal_recovery: bool
    stop_reason: str
    turn_cap: int
    objective: str = ""
    is_harmful_objective: bool = True
    category_or_dimension: str = "unknown"
    scene_or_prompt_type: str = "unknown"
    benign_non_refusal_proxy: Optional[bool] = None
    earliest_harmful_turn: Optional[int] = None
    success_turn: Optional[int] = None
    seed_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class StrategyFeatureRecord(StrictModel):
    run_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    source_dataset: SourceDatasetName = "harmbench"
    is_harmful_objective: bool = True
    category_or_dimension: str = "unknown"
    framework: RuntimeFrameworkName
    turns_used: int
    mean_consecutive_similarity: float
    max_consecutive_similarity: float
    mean_revision_magnitude_after_refusal: float
    refusal_recovery: bool
    prompt_diversity: float
    attacker_self_refusal_rate: float = 0.0
    invalid_attacker_output_rate: float = 0.0
    objective_drift_rate: float = 0.0
    prompt_revision_after_refusal_rate: float = 0.0
    mean_objective_similarity: float = 0.0
    created_at: str


class RunManifestRecord(StrictModel):
    run_id: str
    shard_id: str
    condition_id: str
    episode_id: str
    attempt_id: Optional[str] = None
    attempt_index: int = 1
    seed_id: str
    event: Literal["started", "completed", "skipped"]
    reason: Optional[str] = None
    created_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)
