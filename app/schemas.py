from __future__ import annotations

import base64
from dataclasses import dataclass
from dataclasses import field
from itertools import pairwise
from typing import Annotated
from typing import Any
from typing import Literal
from typing import Union

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from app.config import ModelDisplay, SamplingParams, ToolLoopReasoning
from app.limits import DEFAULT_MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS, MAX_THINKING_TOKENS


class ModalityUnsupportedError(ValueError):
    """Raised when image content is passed to a text-only path."""


class DecodingParams(SamplingParams):
    use_recommended: bool = Field(default=False, strict=True)
    skip_special_tokens: bool | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    stop: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_beam_size(cls, data: Any) -> Any:
        if isinstance(data, dict) and "beam_size" in data:
            raise ValueError("decoding.beam_size is no longer supported")
        return data

    @model_validator(mode="after")
    def _validate_recommended_sampling(self) -> DecodingParams:
        if self.use_recommended and self.repetition_penalty == 0:
            raise ValueError("repetition_penalty must be positive for recommended decoding")
        return self

    def sampling_overrides(self) -> dict[str, float | int]:
        return self.model_dump(include=set(SamplingParams.model_fields), exclude_none=True)


class TextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImageUrlSpec(BaseModel):
    url: str
    detail: Literal["low", "high", "auto"] = "auto"


class ImageContent(BaseModel):
    type: Literal["image_url"] = "image_url"
    image_url: ImageUrlSpec


def _validate_tool_png(url: str) -> None:
    prefix = "data:image/png;base64,"
    limit = 8 * 1024 * 1024
    if not url.startswith(prefix) or len(url) - len(prefix) > 4 * ((limit + 2) // 3):
        raise ValueError("tool images require an inline PNG up to 8 MiB")
    try:
        data = base64.b64decode(url[len(prefix):], validate=True)
    except ValueError:
        raise ValueError("invalid tool image base64") from None
    # Check the envelope of a trusted client's re-encoded RGB image. Never inflate it here.
    if (
        len(data) > limit or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        or not all(1 <= int.from_bytes(data[i:i+4], "big") <= 1536 for i in (16, 20))
        or data[24:29] != b"\x08\x02\x00\x00\x00"
        or not data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82")
    ):
        raise ValueError("expected an RGB PNG up to 1536 pixels per side and 8 MiB")


class AudioUrlSpec(BaseModel):
    url: str


class AudioContent(BaseModel):
    type: Literal["audio_url"] = "audio_url"
    audio_url: AudioUrlSpec


class FileSpec(BaseModel):
    filename: str = Field(min_length=1)
    file_data: str = Field(min_length=1)


class FileContent(BaseModel):
    type: Literal["file"] = "file"
    file: FileSpec


ContentItem = Annotated[
    Union[TextContent, ImageContent, AudioContent, FileContent],
    Field(discriminator="type"),
]
ThinkingMode = Literal["default", "enabled", "disabled"]
ResponseFormatName = Literal["text", "json_schema"]


class JsonSchemaDefinition(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    name: str = Field(min_length=1)
    description: str | None = None
    schema_definition: dict[str, Any] = Field(alias="schema")
    strict: bool = True


class JsonSchemaResponseFormat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["json_schema"]
    json_schema: JsonSchemaDefinition


class ToolDefinition(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str
    parameters: dict[str, Any]


class FunctionTool(BaseModel):
    type: Literal["function"] = "function"
    function: ToolDefinition


class ToolCallFunction(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: ToolCallFunction


class Message(BaseModel):
    """A single message in a multi-turn conversation.

    ``ResponseRequest.instructions`` is the leading system prompt. Models that
    support ordered system messages also accept turn-specific context here.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentItem]
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = Field(default=None, min_length=1)
    reasoning_content: str | None = None

    @model_validator(mode="after")
    def _validate_tool_message(self) -> "Message":
        if self.role == "system" and not isinstance(self.content, str):
            raise ValueError("system messages require text content")
        if self.role == "tool":
            if self.tool_call_id is None:
                raise ValueError("tool messages require a tool_call_id")
            if isinstance(self.content, list):
                match self.content:
                    case [TextContent(text=text), ImageContent(image_url=image)] if text.strip():
                        _validate_tool_png(image.url)
                    case _:
                        raise ValueError("expected a text receipt followed by one image")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is only allowed on tool messages")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("tool_calls are only allowed on assistant messages")
        if self.reasoning_content is not None and self.role != "assistant":
            raise ValueError("reasoning_content is only allowed on assistant messages")
        return self


class ResponseRequest(BaseModel):
    model: str
    input: str | list[ContentItem] | None = None
    messages: list[Message] | None = None
    instructions: str | None = None
    tools: list[FunctionTool] = Field(default_factory=list)
    tool_choice: Literal["auto", "none"] = "auto"
    parallel_tool_calls: bool = Field(
        default=False,
        description="Allow a vllm_serve model to return multiple tool calls in one response.",
    )
    fairness_key: str | None = Field(default=None, max_length=128)
    allow_remote: bool = False
    prompt_cache_key: str | None = Field(default=None, min_length=1)
    stream: bool = False
    return_prompt_text: bool = Field(
        default=False, strict=True, description="Request the rendered prompt on a verified local vLLM stream.",
    )
    stream_batch_ms: int = Field(
        default=0, ge=0, le=100,
        description="Maximum wait to combine consecutive text deltas after the first delta. Zero disables batching.",
    )
    thinking: ThinkingMode = "default"
    reasoning_effort: str | None = Field(default=None, min_length=1, max_length=32)
    thinking_token_budget: int | None = Field(default=None, ge=1, le=MAX_THINKING_TOKENS)
    response_format: JsonSchemaResponseFormat | None = None
    mm_processor_kwargs: dict[str, int] | None = Field(
        default=None,
        description=(
            "Per-request multimodal processor values for a vllm_serve model, for example "
            "Gemma 4's {'max_soft_tokens': 560}. Each key must be one the model configures in "
            "vllm_mm_processor_kwargs, and each value at most the configured one."
        ),
    )
    decoding: DecodingParams = Field(default_factory=DecodingParams)

    @model_validator(mode="before")
    @classmethod
    def _reject_translation_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for field in ("source_lang_code", "target_lang_code"):
                if field in data:
                    raise ValueError(f"{field} is no longer supported")
        return data

    @field_validator("mm_processor_kwargs", mode="before")
    @classmethod
    def _normalize_mm_processor_kwargs(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("mm_processor_kwargs must be an object of {key: int}")
        normalized: dict[str, int] = {}
        for key, raw in value.items():
            name = str(key).strip()
            if name == "":
                raise ValueError("mm_processor_kwargs keys must not be blank")
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
                raise ValueError(f"mm_processor_kwargs['{name}'] must be a positive integer")
            normalized[name] = raw
        return normalized

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _normalize_reasoning_effort(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("reasoning_effort must be a string")
        normalized = value.strip().lower()
        if normalized == "":
            raise ValueError("reasoning_effort must not be blank")
        return normalized

    @field_validator("fairness_key", mode="before")
    @classmethod
    def _normalize_fairness_key(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("fairness_key must be a string")
        normalized = value.strip()
        if normalized == "":
            raise ValueError("fairness_key must not be blank")
        return normalized

    @model_validator(mode="after")
    def _require_input_or_messages(self) -> "ResponseRequest":
        if self.stream_batch_ms and not self.stream:
            raise ValueError("stream_batch_ms requires stream=true")
        if self.response_format is not None and self.stream:
            raise ValueError("response_format is not supported with stream=true")
        if self.uses_tools and not self.stream:
            raise ValueError("tools and tool messages require stream=true")
        if self.messages is not None:
            if len(self.messages) == 0:
                raise ValueError("messages must not be empty")
            if self.messages[-1].role not in {"user", "tool"}:
                raise ValueError("the last message must have role 'user' or 'tool'")
            if self.has_tool_image:
                self._validate_image_batch()
            for previous, current in pairwise(self.messages):
                if (previous.tool_calls and current.role == "system") or (
                    previous.role == "system" and current.role == "tool"
                ):
                    raise ValueError("system messages cannot split a tool call from its results")
        elif self.input is None:
            raise ValueError("provide either 'input' or 'messages'")
        return self

    @property
    def has_tool_image(self) -> bool:
        return any(m.role == "tool" and isinstance(m.content, list) for m in self.messages or ())

    def _validate_image_batch(self) -> None:
        if self.input is not None or self.mm_processor_kwargs or sum(
            not isinstance(item, TextContent) for item in self._content_items()
        ) != 1:
            raise ValueError("a tool image must be the only media item, with no processor overrides")
        messages = self.messages
        index = next(i for i, m in enumerate(messages) if m.role == "tool" and isinstance(m.content, list))
        start, end = index, index + 1
        while start and messages[start - 1].role == "tool":
            start -= 1
        while end < len(messages) and messages[end].role == "tool":
            end += 1
        calls = [call.id for call in messages[start - 1].tool_calls] if start else []
        if len(set(calls)) != len(calls) or calls != [m.tool_call_id for m in messages[start:end]]:
            raise ValueError("image batch results must match the preceding tool calls in order")

    @property
    def uses_tools(self) -> bool:
        return bool(self.tools) or any(
            message.role == "tool" or message.tool_calls for message in self.messages or []
        )

    @property
    def has_image_content(self) -> bool:
        return any(
            isinstance(item, ImageContent)
            for item in self._content_items()
        )

    @property
    def has_audio_content(self) -> bool:
        return any(
            isinstance(item, AudioContent)
            for item in self._content_items()
        )

    @property
    def has_file_content(self) -> bool:
        return any(
            isinstance(item, FileContent)
            for item in self._content_items()
        )

    def _content_items(self) -> list[ContentItem]:
        items: list[ContentItem] = []
        if isinstance(self.input, list):
            items.extend(self.input)
        for message in self.messages or []:
            if isinstance(message.content, list):
                items.extend(message.content)
        return items

    def text_input_or_raise(self) -> str:
        """Return the request input flattened to plain text.

        For string input, returns it unchanged (backwards-compat).
        For list input, joins all TextContent items. Raises
        ``ModalityUnsupportedError`` if any ImageContent is present.
        """
        if self.input is None:
            raise ModalityUnsupportedError(
                "this backend requires 'input'; multi-turn 'messages' is not supported"
            )
        if isinstance(self.input, str):
            return self.input
        text_parts: list[str] = []
        for item in self.input:
            if isinstance(item, (ImageContent, AudioContent, FileContent)):
                raise ModalityUnsupportedError(
                    f"{item.type} content is not supported by this model"
                )
            text_parts.append(item.text)
        return "".join(text_parts)


class OutputText(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str


class ResponseMetrics(BaseModel):
    engine_queue_wait_ms: float | None = None
    backend_inference_wall_ms: float | None = None
    engine_total_wall_ms: float | None = None
    engine_outside_backend_wall_ms: float | None = None
    pool_total_wall_ms: float | None = None
    engine_tokenize_ms: float | None = None
    gpu_time_to_first_token_ms: float | None = None
    gpu_generate_total_ms: float | None = None
    gpu_decode_after_first_token_ms: float | None = None
    engine_prompt_tokens: int | None = None
    engine_cached_prompt_tokens: int | None = None
    engine_output_tokens: int | None = None
    engine_reasoning_tokens: int | None = None
    engine_context_window: int | None = None
    engine_finish_reason: str | None = None
    engine_tokens_per_second: float | None = None


class ResponseEnvelope(BaseModel):
    id: str
    object: Literal["response"] = "response"
    model: str
    output: list[OutputText]
    output_text: str
    reasoning_text: str | None = None
    metrics: ResponseMetrics = Field(default_factory=ResponseMetrics)
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Backend response metadata; upstream_response excludes generated message content.",
    )


class AdminLoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_inflight: int | None = Field(default=None, ge=1)
    vllm_max_model_len: int | None = Field(default=None, ge=256)
    vllm_kv_cache_dtype: str | None = None
    vllm_kv_cache_memory_bytes: int | None = Field(default=None, ge=1)
    vllm_max_pixels: int | None = Field(default=None, ge=1)
    vllm_speculative_method: str | None = None
    vllm_speculative_model: str | None = None
    vllm_speculative_moe_backend: str | None = None
    vllm_speculative_attention_backend: str | None = None
    vllm_num_speculative_tokens: int | None = Field(default=None, ge=1)
    trtllm_max_seq_len: int | None = Field(default=None, ge=1)
    trtllm_kv_cache_memory_bytes: int | None = Field(default=None, ge=1)
    trtllm_max_num_tokens: int | None = Field(default=None, ge=1)
    trtllm_enable_chunked_prefill: bool | None = None
    trtllm_kv_cache_dtype: str | None = None
    sglang_context_length: int | None = Field(default=None, ge=1)
    sglang_mem_fraction_static: float | None = Field(default=None, gt=0.0, le=1.0)
    sglang_max_total_tokens: int | None = Field(default=None, ge=1)
    sglang_chunked_prefill_size: int | None = None
    sglang_kv_cache_dtype: str | None = None
    sglang_speculative_algorithm: str | None = None
    sglang_speculative_draft_model: str | None = None
    sglang_speculative_num_steps: int | None = Field(default=None, ge=1)
    sglang_speculative_num_draft_tokens: int | None = Field(default=None, ge=1)
    sglang_speculative_eagle_topk: int | None = Field(default=None, ge=1)
    llama_server_n_ctx: int | None = Field(default=None, ge=1)
    llama_server_image_max_tokens: int | None = Field(default=None, ge=1)
    llama_server_spec_type: str | None = None
    llama_server_spec_draft_n_max: int | None = Field(default=None, ge=1, le=6)
    llama_server_spec_draft_p_min: float | None = Field(default=None, ge=0.0, le=1.0)


class ThinkingTokenBudgetCapability(BaseModel):
    minimum: int = Field(default=1, ge=1)
    maximum: int = Field(ge=1, le=MAX_THINKING_TOKENS)


class ModelCapabilities(BaseModel):
    modalities: list[Literal["text", "image", "audio"]] = Field(
        default_factory=lambda: ["text"]
    )
    file_inputs: bool = False
    multi_turn: bool = False
    ordered_system_messages: bool = False
    tool_calling: bool = False
    tool_image_tokens: int | None = None
    tool_loop_reasoning: ToolLoopReasoning = "always"
    thinking_modes: list[ThinkingMode] = Field(default_factory=lambda: ["default"])
    reasoning_efforts: list[str] = Field(default_factory=list)
    reasoning_default: str | None = None
    max_output_tokens: int = Field(default=DEFAULT_MAX_OUTPUT_TOKENS, ge=1, le=MAX_OUTPUT_TOKENS)
    thinking_token_budget: ThinkingTokenBudgetCapability | None = None
    response_formats: list[ResponseFormatName] = Field(default_factory=lambda: ["text"])


class AdminFairnessKeyEntry(BaseModel):
    fairness_key: str | None = None
    pending: int = Field(default=0, ge=0)
    active: int = Field(default=0, ge=0)
    weight: float = Field(default=1.0, gt=0.0)
    score: float = Field(default=0.0, ge=0.0)
    rejected_per_key_limit: int = Field(default=0, ge=0)
    rejected_executor_limit: int = Field(default=0, ge=0)


class AdminFairnessSnapshot(BaseModel):
    rejected_per_key_limit: int = Field(default=0, ge=0)
    rejected_executor_limit: int = Field(default=0, ge=0)
    keys: list[AdminFairnessKeyEntry] = Field(default_factory=list)


class AdminModelEntry(BaseModel):
    name: str
    display: ModelDisplay | None = None
    resolved_backend: str
    context_limit_tokens: int | None = Field(default=None, gt=0)
    configured_enabled: bool
    runtime_state: Literal["unloaded", "loading", "loaded", "unloading", "failed"]
    is_loaded: bool
    inflight_requests: int = Field(default=0, ge=0)
    queue_depth: int = Field(default=0, ge=0)
    runtime_inflight: int = Field(default=0, ge=0)
    configured_target_inflight: int = Field(default=1, ge=1)
    effective_target_inflight: int = Field(default=1, ge=1)
    fairness: AdminFairnessSnapshot = Field(default_factory=AdminFairnessSnapshot)
    last_error: str | None = None
    vram_estimate_mib: int | None = Field(default=None, ge=0)
    vram_estimate_source: Literal["observed_load_delta", "model_artifact_size", "unavailable"] = "unavailable"
    load_constraints: dict[str, Any] = Field(default_factory=dict)
    load_override: dict[str, Any] = Field(default_factory=dict)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)
    definition: dict[str, Any] = Field(default_factory=dict)


class AdminModelsEnvelope(BaseModel):
    models: list[AdminModelEntry] = Field(default_factory=list)


class AdminSettingsReloadEnvelope(BaseModel):
    added_models: list[str] = Field(default_factory=list)
    removed_models: list[str] = Field(default_factory=list)
    updated_models: list[str] = Field(default_factory=list)
    unchanged_models: list[str] = Field(default_factory=list)
    service_restart_required: bool = False


class AdminGpuMemoryDevice(BaseModel):
    index: int
    name: str
    used_mib: int = Field(ge=0)
    total_mib: int = Field(ge=0)
    used_over_total: str


class AdminGpuMemoryModelEstimate(BaseModel):
    name: str
    runtime_state: Literal["unloaded", "loading", "loaded", "unloading", "failed"]
    is_loaded: bool
    configured_target_inflight: int = Field(default=1, ge=1)
    effective_target_inflight: int = Field(default=1, ge=1)
    vram_estimate_mib: int | None = Field(default=None, ge=0)
    vram_estimate_source: Literal["observed_load_delta", "model_artifact_size", "unavailable"] = "unavailable"


class AdminGpuMemoryEnvelope(BaseModel):
    gpus: list[AdminGpuMemoryDevice] = Field(default_factory=list)
    models: list[AdminGpuMemoryModelEstimate] = Field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class EngineResult:
    text: str
    metrics: ResponseMetrics = field(default_factory=ResponseMetrics)
    reasoning_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: tuple[ToolCall, ...] = ()
    discarded_tool: str | None = None
