# llm-pool

`llm-pool` is a FastAPI service for running local and remote language models
through one API. It loads and unloads models and reports model and GPU status.
Requests can carry text, model-dependent image or audio input, and supported
document files. Its scheduler shares model capacity between clients and limits
how much work may wait in a queue.

![The Workbench loaded-models view, listing each loaded model with its state, backend, and VRAM use](docs/images/wb-llm-pool-models.png)

*Loaded models in the Workbench.*

## Index

**Overview**

- [What It Does](#what-it-does)
- [Repository Role](#repository-role)
- [Related Repositories](#related-repositories)
- [Code Map](#code-map)

**Using the API**

- [API Surface](#api-surface)
- [Inference Example](#inference-example)
- [Request Fields](#request-fields)
- [Structured JSON Output](#structured-json-output)
- [Multimodal Input](#multimodal-input)
- [Multi-turn Conversations](#multi-turn-conversations)
- [Tool calling](#tool-calling)

**Runtime & Backends**

- [Runtime Model](#runtime-model)
- [Configuration](#configuration)
- [Client Fairness](#client-fairness)
- [In-process Backends](#in-process-backends) — CT2, ExLlamaV3, llama_cpp, vLLM
  - [CT2 (CTranslate2)](#ct2-ctranslate2)
  - [ExLlamaV3](#exllamav3)
  - [llama_cpp (in-process GGUF)](#llama_cpp-in-process-gguf)
  - [vLLM](#vllm)
- [Pool-managed Backends](#pool-managed-backends) — llama_server, vllm_serve, trtllm_serve, sglang_serve
  - [llama_server](#llama_server)
  - [vllm_serve](#vllm_serve)
  - [trtllm_serve](#trtllm_serve)
  - [sglang_serve](#sglang_serve)
- [Remote Backends](#remote-backends) — openai_remote, anthropic_remote
  - [Anthropic Messages API](#anthropic-messages-api)
  - [Remote prompt caching](#remote-prompt-caching)
  - [Remote file input](#remote-file-input)
- [Replicas](#replicas)

**Performance & Operations**

- [Timing Metrics](#timing-metrics)
- [Local Benchmark Snapshot](#local-benchmark-snapshot)
- [Development](#development)
- [Tests](#tests)
- [Deployment Notes](#deployment-notes)

**Reference**

- [Upstream Projects](#upstream-projects)
- [License](#license)

## What It Does

- exposes one inference API for multiple model runtimes
- supports local CT2, ExLlamaV3, `llama_cpp`/GGUF, managed native `llama-server`, in-process vLLM, managed `vllm serve`, and managed TensorRT-LLM backends
- calls remote OpenAI-compatible models only when a request explicitly allows remote execution
- accepts text input everywhere, image and audio input on models that advertise those capabilities, and document files on explicitly configured remote models
- supports single-turn `input` requests and backend-dependent multi-turn `messages` requests
- returns JSON responses or service-side SSE events from the same endpoint
- includes per-request timing and token metrics when the selected backend can report them
- exposes admin endpoints for model state, load/unload, runtime load overrides, and GPU memory estimates
- queues requests per model, shares capacity between clients, and limits how many requests may wait

## Repository Role

`llm-pool` is the model runtime service. It owns:

- the public LLM HTTP API
- runtime configuration loading from `settings.json` plus optional local overrides
- backend adapters
- model load/unload lifecycle
- scheduler and replica routing
- admin metadata used by UI clients

It does not own browser workflows, image generation, TTS, ASR, or persistent model-definition editing. Those are handled by sibling services or clients.

## Related Repositories

- `llm-workbench`: browser UI that calls the public and admin APIs.
- `image-pool`: image generation service.
- `tts-pool`: text-to-speech service.
- `asr-pool`: speech-to-text service.

The names above describe the local project family. This repo should remain usable without importing those projects.

## Code Map

| Path | Role |
| --- | --- |
| `app/main.py` | FastAPI app factory and HTTP endpoints. |
| `app/schemas.py` | Request, response, admin, metrics, and capability schemas. |
| `app/config.py` | Settings model, JSON loading, local override merge, and config coercion. |
| `app/engine/router.py` | Runtime registry, load/unload orchestration, scheduler integration, admin payloads. |
| `app/engine/scheduler.py` | Per-model weighted fairness queues, target-inflight scheduling, and replica dispatch. |
| `app/engine/common.py` | Shared backend metadata, capability helpers, stop strings, GPU memory helpers. |
| `app/engine/ct2.py` | CTranslate2 runtime adapter. |
| `app/engine/exllamav3.py` | ExLlamaV3 runtime adapter. |
| `app/engine/llama_cpp.py` | In-process llama.cpp GGUF adapter. |
| `app/engine/llama_server.py` | Managed native `llama-server` subprocess adapter. |
| `app/engine/vllm.py` | In-process vLLM adapter. |
| `app/engine/vllm_serve.py` | Managed `vllm serve` subprocess adapter. |
| `app/engine/trtllm_serve.py` | Managed `trtllm-serve` subprocess adapter. |
| `app/engine/sglang_serve.py` | Managed `sglang serve` subprocess adapter. |
| `app/engine/openai_remote.py` | Remote OpenAI-compatible Chat Completions adapter. |
| `app/engine/anthropic_remote.py` | Remote Anthropic Messages API adapter. |
| `config/settings.json` | Shared model and service defaults. |
| `config/local.json` | Optional ignored machine-local overrides. |
| `config/trtllm/` | TensorRT-LLM server configuration files passed to `trtllm-serve`. |
| `docs/` | Runtime notes, admin API notes, scheduler notes, and backend investigations. |
| `deploy/systemd/` | User-service helper scripts and deployment notes. |
| `tests/` | Unit tests for config, routing, schemas, and backend adapter behavior. |

## Runtime Model

At startup the service loads `config/settings.json`, merges `config/local.json` over it when present, builds a router, and loads configured models with `enabled: true`.

At runtime:

- `POST /v1/admin/settings/reload` rereads `settings.json` and `local.json` without loading or unloading models. Its response reports whether service changes still require a restart.
- `POST /v1/admin/models/{model_name}/load` loads a known configured model.
- `POST /v1/admin/models/{model_name}/unload` unloads a loaded model.
- load and unload changes are temporary; they do not modify the JSON configuration.
- a model must be known in the merged settings before the admin API can load it.
- backend-specific load overrides are accepted for supported runtime knobs, but are temporary.

A runtime model currently runs in one of three different shapes:

- in-process Python runtimes: CT2, ExLlamaV3, `llama_cpp`/GGUF, vLLM
- managed local subprocess runtimes: `llama_server`, `vllm_serve`, `trtllm_serve`, `sglang_serve`
- remote upstream API runtimes: `openai_remote`, `anthropic_remote`

The managed subprocess backends are useful when native upstream dependencies, CUDA libraries, or backend build variants should be isolated from the main Python API process.

## API Surface

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/responses` | Run inference with per-model queueing and client fairness. `stream: false` returns one JSON envelope; `stream: true` returns Server-Sent Events. |
| `GET /v1/models` | List currently loaded public model ids. |
| `GET /v1/admin/models` | List all configured models plus runtime state, queue state, replica state, capabilities, load constraints, and model definition metadata. |
| `GET /v1/admin/gpu-memory` | Return current GPU memory usage and approximate per-model VRAM estimates. |
| `POST /v1/admin/settings/reload` | Reread the merged model catalog and report whether service settings require a restart. |
| `POST /v1/admin/models/{model_name}/load` | Load one configured model with optional temporary settings. |
| `POST /v1/admin/models/{model_name}/unload` | Gracefully unload one loaded model. |

See [runtime-admin-api.md](docs/runtime-admin-api.md) for the complete admin
contract, including lifecycle states, response fields, load overrides, and
errors.

## Inference Example

Request:

```json
{
  "model": "google_gemma-4-26B-A4B-it-Q4_K_M-gguf",
  "input": "The weather is pleasant today, and I would like to take a walk in the park after lunch.",
  "instructions": "Translate to Dutch. Return only the translation.",
  "fairness_key": "workbench",
  "stream": false,
  "decoding": {
    "beam_size": 1,
    "top_k": 1,
    "top_p": 1.0,
    "temperature": 0.1,
    "repetition_penalty": 1.0,
    "max_tokens": 256
  }
}
```

Response:

```json
{
  "id": "resp_123",
  "object": "response",
  "model": "google_gemma-4-26B-A4B-it-Q4_K_M-gguf",
  "output": [
    {
      "type": "output_text",
      "text": "Het weer is aangenaam vandaag en ik zou na de lunch graag een wandeling in het park willen maken."
    }
  ],
  "output_text": "Het weer is aangenaam vandaag en ik zou na de lunch graag een wandeling in het park willen maken.",
  "reasoning_text": null,
  "metadata": {},
  "metrics": {
    "backend_inference_wall_ms": 138.1,
    "engine_total_wall_ms": 138.6,
    "engine_outside_backend_wall_ms": 0.5,
    "pool_total_wall_ms": 139.0,
    "engine_tokenize_ms": null,
    "gpu_time_to_first_token_ms": null,
    "gpu_generate_total_ms": 138.4,
    "gpu_decode_after_first_token_ms": null,
    "engine_prompt_tokens": 47,
    "engine_cached_prompt_tokens": null,
    "engine_output_tokens": 23,
    "engine_context_window": null,
    "engine_finish_reason": "stop",
    "engine_tokens_per_second": 166.2
  }
}
```

`reasoning_text` contains provider reasoning when available. `metrics.engine_finish_reason`
mirrors the first upstream completion choice's finish reason. `metadata` is an
extensible object. Chat-completions backends place stable, non-content upstream
fields in `metadata.upstream_response`; generated message text and token-level
logs stay out because they can duplicate prompt or output content.

For `vllm_serve`, `engine_context_window` is the loaded model's effective token
limit. The pool starts vLLM with `--enable-prompt-tokens-details` to report
cached prompt tokens as `engine_cached_prompt_tokens`. Each value is `null`
when vLLM does not report it.

`stream: true` returns Server-Sent Events. It emits:

- `response.created`
- `response.reasoning_text.delta`
- `response.output_text.delta`
- `response.metrics`
- `response.completed`

`response.completed.finish_reason` matches `metrics.engine_finish_reason`. Concatenated
`response.output_text.delta` values equal `response.completed.output_text`.

`vllm_serve` and `openai_remote` forward text and reasoning as the backend
generates them. Other backends split a completed response into SSE events.

To inspect the text produced by a local vLLM chat template, send
`"stream": true` and `"return_prompt_text": true`. On an
[enabled model](docs/runtime-admin-api.md#rendered-prompts), look for
`metadata.prompt_text` in `response.completed`. The field is optional.
It can contain instructions, tool results and private conversation text.
Use the engine's token counts for context usage.

With `stream_batch_ms`, the first delta of each kind goes out immediately.
Later adjacent deltas of the same kind can share a buffer of up to 256
characters. A single delta of 256 characters or more goes out immediately.
The wait starts when the pool picks up a delta. The pool flushes before
changing kind or sending the final events.

For both live backends, admission errors return an HTTP error. After admission,
the pool sends HTTP 200 and `response.created`. Check the terminal event.
A provider rejection, a timeout or a truncated stream produces
`response.failed`. Only `response.completed` carries assembled tool calls.

Closing a live stream cancels the queued request or closes the active upstream
chat connection. The scheduler releases the slot when the worker exits. A
queued cancellation incurs no fairness charge. For a running request the
pool records `cancelled` and keeps any usage received before cancellation.
A remote provider may still bill for submitted work.

## Request Fields

| Field | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `model` | `string` | yes | none | Must match a loaded public model id. |
| `input` | `string \| array` | conditional | none | Single-turn input. Provide either `input` or `messages`. |
| `messages` | `array` | conditional | none | Multi-turn conversation. The final message has role `user` or, for tool-enabled streaming models, `tool`. See `capabilities.multi_turn`. |
| `tools` | `array` | no | `[]` | Function definitions for native SSE. Requires `stream: true` and `capabilities.tool_calling`. |
| `tool_choice` | `string` | no | `"auto"` | With `tools`, use `"auto"` to allow calls or `"none"` to request an answer without calls. |
| `parallel_tool_calls` | `boolean` | no | `false` | Set to `true` to allow more than one call per response when `tools` is set. |
| `instructions` | `string \| null` | no | `null` | System prompt or high-level guidance. Without it, or when empty, `vllm_serve`, `llama_server`, `sglang_serve`, `trtllm_serve`, `openai_remote` and `anthropic_remote` send no system prompt; the in-process backends (`vllm`, `llama_cpp`, `ct2`, `exllamav3`) send a fixed one, and a model's chat template may add its own default. Omit for `translategemma_template`. |
| `source_lang_code` | `string \| null` | no | `null` | Source language for translation models. For `translategemma_template`, omit it or use `"auto"`/`"mixed"` to translate mixed-source input. |
| `target_lang_code` | `string \| null` | no | `null` | Required for `prompt_format: "translategemma_template"`. |
| `allow_remote` | `boolean` | no | `false` | Must be `true` for all remote models. |
| `fairness_key` | `string \| null` | no | `null` | Stable client or work-category name. It is trimmed and limited to 128 characters. Requests without a key share one queue. |
| `prompt_cache_key` | `string \| null` | no | `null` | Stable conversation or task key used as a remote prompt-cache hint. It is forwarded only when the selected remote model opts in. It does not replace `messages`. |
| `stream` | `boolean` | no | `false` | `false` returns one JSON response; `true` returns SSE events. |
| `return_prompt_text` | `boolean` | no | `false` | Request the rendered prompt on an enabled local `vllm_serve` stream. Other requests ignore this option. |
| `stream_batch_ms` | `int` | no | `0` | Buffer adjacent native SSE deltas for up to 100 ms. Set a value from `1` to `100` to opt in on `vllm_serve` or `openai_remote`. Nonzero requires `stream: true`. |
| `thinking` | `"default" \| "enabled" \| "disabled"` | no | `"default"` | Request-level thinking override. Accepted values are advertised per model in `capabilities.thinking_modes`. |
| `reasoning_effort` | `string \| null` | no | `null` | Provider-defined thinking level. Accepted values are advertised in `capabilities.reasoning_efforts`; a non-`none` effort enables thinking. |
| `thinking_token_budget` | `int \| null` | no | `null` | Upper bound for thinking tokens. Supported only when `capabilities.thinking_token_budget` is present; it must be less than `decoding.max_tokens`. |
| `response_format` | `object \| null` | no | `null` | Strict JSON Schema output. Supported only by non-streaming `vllm_serve` requests. |
| `mm_processor_kwargs` | `object \| null` | no | `null` | Per-request multimodal processor values, `{key: positive int}`, forwarded to vLLM. Supported only by `vllm_serve` models; each key must be configured in the model's `vllm_mm_processor_kwargs` (with any load override applied), and each value may lower, not raise, the configured one. The pool checks only that ceiling: a model may accept fewer values below it (Gemma 4's `max_soft_tokens`: 70, 140, 280, 560, 1120), and vLLM rejects the others. |
| `decoding` | `object` | no | `{}` | Omitted subfields use `engine.decoding` defaults where defined. |

`fairness_key` is used only for queueing inside `llm-pool`. The selected model
never receives it. Use a small, stable set of keys; do not create a new key for
every request.

Supported `decoding` fields:

| Field | Type | Notes |
| --- | --- | --- |
| `use_recommended` | `bool` | Use the model's [sampling profile](docs/runtime-admin-api.md#model-specific-sampling) for the selected thinking level. Defaults to `false`. Supported by `vllm_serve` and `openai_remote`. |
| `beam_size` | `int` | Used by CT2. Accepted but ignored by most sampling backends. |
| `top_k` | `int` | Used by CT2, ExLlamaV3, `llama_cpp`, `trtllm_serve`, `sglang_serve`, vLLM, and `vllm_serve`. Ignored by `llama_server` and `anthropic_remote`. See below for `openai_remote`. |
| `top_p` | `float` | Sampling control where supported. |
| `min_p` | `float` | Minimum probability relative to the most likely token, from 0 to 1. Supported only by `vllm_serve`. |
| `temperature` | `float` | Sampling control where supported. |
| `presence_penalty` | `float` | From -2 to 2, inclusive. Forwarded only by `vllm_serve`. Other backends return `400 presence_penalty_unsupported`. No `engine.decoding` default. |
| `skip_special_tokens` | `bool` | Forwarded only by `vllm_serve`; `false` keeps special tokens in the output text. Other backends return `400 skip_special_tokens_unsupported`. No `engine.decoding` default; omitted, vLLM drops them. |
| `repetition_penalty` | `float` | Repetition penalty where supported. `vllm_serve` forwards it only with `use_recommended: true`. |
| `max_tokens` | `int` | Output limit for one request, including reasoning tokens. Check `capabilities.max_output_tokens` in `GET /v1/admin/models`. The default ceiling is 4,096. A `vllm_serve` profile can allow up to 8,192. |
| `stop` | `list[string]` | Extra stop strings merged with model-format stop strings where applicable. |

With `use_recommended: true`, explicit sampling values override the selected
profile. The upstream server supplies any missing values. Output limits and
thinking budgets stay independent of the profile.

OpenAI-compatible models accept `temperature`, `top_p`, `max_tokens` and `stop`.
They ignore `beam_size`. They reject `top_k` and `repetition_penalty` with
`use_recommended: true` and ignore both otherwise.

Anthropic V1 maps `max_tokens` and `stop` to native Messages API fields. With API version `2026-10-21`, the adapter accepts and ignores `temperature`, `top_p`, `top_k`, `beam_size`, and `repetition_penalty`.

At `temperature: 0`, vLLM uses greedy decoding and disables top-k and top-p
filtering, so `top_k` does not affect the result in that mode.

## Structured JSON Output

Non-streaming `vllm_serve` requests can constrain generated output with a strict
JSON Schema:

```json
{
  "model": "local-model",
  "input": "Translate this text.",
  "stream": false,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "translation_result",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "translation": { "type": "string" },
          "preserved_source_terms": {
            "type": "array",
            "items": { "type": "string" }
          }
        },
        "required": ["translation", "preserved_source_terms"],
        "additionalProperties": false
      }
    }
  }
}
```

The generated JSON remains a string in `output_text`. The caller parses that
string according to the submitted schema.

This field is intentionally limited to `vllm_serve`. Other backends return
`response_format_unsupported`. Structured output cannot be combined with
`stream: true`. Clients can inspect `capabilities.response_formats`; supported
`vllm_serve` models report `["text", "json_schema"]`.

## Multimodal Input

A plain string is text input. An array uses the OpenAI-style content-item shape:

```json
{
  "model": "gemma-4-26b-a4b-it-ud-q5ks-llama-server",
  "instructions": "Describe the image briefly.",
  "input": [
    { "type": "text", "text": "What does this menu say?" },
    { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..." } }
  ],
  "stream": false,
  "decoding": {
    "temperature": 0,
    "max_tokens": 512
  }
}
```

Content item types:

- `{ "type": "text", "text": "..." }`
- `{ "type": "image_url", "image_url": { "url": "...", "detail": "auto" } }`
- `{ "type": "audio_url", "audio_url": { "url": "data:audio/wav;base64,..." } }`
- `{ "type": "file", "file": { "filename": "paper.pdf", "file_data": "data:application/pdf;base64,..." } }`

Image URLs may be `data:image/...;base64,...`, `file://...`, or `http(s)://...` depending on the backend's own loader support.
Audio URL support also depends on the backend.
File data must be a base64 data URL. File support is currently limited to `openai_remote` models with an explicit `remote_file_mode`.

Important behavior:

- Use `capabilities.modalities` from `GET /v1/admin/models` to determine which input types a model accepts.
- `capabilities.file_inputs` tells clients whether a remote model accepts `file` content items.
- A model declares image or audio support with values such as `"modalities": ["text", "image", "audio"]`; the default is `["text"]`.
- Text-only models reject image content with `modality_unsupported`.
- Models without configured file support reject file content with `file_input_unsupported`.
- `llama_server`, vLLM, `vllm_serve`, `trtllm_serve`, `sglang_serve`, and remote OpenAI-compatible vision models are the current intended vision paths.
- `vllm_serve` is the supported local audio path; clients should send audio only when the model advertises that modality.
- In-process GGUF via `llama-cpp-python` remains text-only.
- A text-only content array is accepted by text backends and concatenated into one prompt.

## Multi-turn Conversations

Instead of single-turn `input`, a request can provide `messages`:

```json
{
  "model": "qwen2.5-vl-3b",
  "instructions": "You are concise.",
  "messages": [
    { "role": "user", "content": "My favorite color is teal." },
    { "role": "assistant", "content": "Got it." },
    { "role": "user", "content": "What is my favorite color?" }
  ],
  "stream": false,
  "decoding": {
    "temperature": 0,
    "max_tokens": 32
  }
}
```

Rules:

- Ordinary turns use `user` and `assistant` roles. Tool-enabled streams also accept `tool` messages.
- `instructions` carries the leading system prompt. When the model advertises `capabilities.ordered_system_messages`, text-only `system` messages in `messages` stay in their supplied positions. Profiles can disable this with `ordered_system_messages: false` on `vllm_serve` or enable it with `ordered_system_messages: true` on `openai_remote` when the provider supports it.
- A `system` message cannot come between a tool call and its results or split its results.
- The final message is either a `user` message or a tool result.
- a message `content` may be a plain string or a text/image/audio content array.
- `capabilities.multi_turn` tells clients whether the selected model accepts this path.

Current support:

- `anthropic_remote`: multi-turn text through the native Anthropic Messages API.
- `llama_server`: multi-turn text and image, depending on model capabilities.
- `openai_remote`: multi-turn text, image, and configured document-file input.
- `trtllm_serve`: multi-turn text and image, depending on model capabilities.
- `sglang_serve`: multi-turn text and image, depending on model capabilities.
- `vllm`: multi-turn text and image, depending on model capabilities.
- `vllm_serve`: multi-turn text, image, and audio, depending on model capabilities.
- `llama_cpp`: text-only multi-turn for selected prompt formats: `generic`, `mistral_template`, `qwen3_template`, and `gemma4_template`.
- CT2 and ExLlamaV3: single-turn `input` only.

## Tool calling

Use `tools` with `stream: true`. Each definition has `type: "function"` and a
`function` object with `name`, `description`, and `parameters` as JSON Schema.
On `vllm_serve`, enable `--enable-auto-tool-choice` and `--tool-call-parser`.
On `openai_remote`, set `remote_tool_calling: true` for a provider that supports
function tools. The admin models endpoint reports `capabilities.tool_calling`.
A request to a model without tool support returns HTTP 400 with `tools_unsupported`.

When `response.completed` contains `tool_calls`, append one `assistant` message
to `messages`. Copy `output_text` to `content`, even when empty, and include
the entire `tool_calls` array. Append one `tool` message per call with the
matching `tool_call_id` and the result as string `content`. Keep these messages
in every subsequent request for this user turn. For the final answer, you can keep
the same `tools` and set `"tool_choice": "none"`. This can help reuse a cached
prompt prefix. Providers may render the prompt differently. The client must
still reject any calls it receives after closing the tools.

With definitions and `"tool_choice": "none"`, a stream that ends with
`"stop"` can contain only reasoning. Check for an empty `output_text`
before displaying an answer. The pool keeps reasoning separate and
leaves any retry to the client.

The model setting `tool_loop_reasoning` tells clients when to include earlier
reasoning in the same turn. Read it from `capabilities.tool_loop_reasoning`
on `GET /v1/admin/models`. The client knows when it has closed the tools
and applies the setting when building each request.

| Setting | While any tool is available | After the client closes all tools |
| --- | --- | --- |
| `always` (default) | Include | Include |
| `except_when_closed` | Include | Omit |
| `never` | Omit | Omit |

To include reasoning, copy each assistant reply's `response.completed.reasoning_text`
once to `reasoning_content` when it is a string. It already includes the
streamed deltas. Replayed reasoning counts toward the context limit.
The model can still think on every request under all three settings.

[Google recommends keeping Gemma 4's thoughts with tool calls](https://huggingface.co/google/gemma-4-26B-A4B-it#3-multi-turn-conversations).
The 26B A4B NVIDIA NVFP4 profile uses `never` because Gemma often failed
to finish after losing access to a tool in an OmniChat trial with thinking
enabled on vLLM 0.35.0. In 72 turns per setting, Gemma gave a correct answer
or explained a failure honestly 38 times with `always`, 53 with
`except_when_closed` and 52 with `never`. We chose `never` for the lower
tool call count (184 versus 202 with `except_when_closed`) and lower token
use across the 37 tasks Gemma solved under all three settings.

DeepSeek expects reasoning from every previous assistant reply when thinking is
on and the request includes tools. Copy each reply's
`response.completed.reasoning_text` to its `reasoning_content` field, including
an empty string. Set `remote_thinking` explicitly on profiles that require
reasoning replay so the pool knows when thinking is enabled.

## Configuration

Shared defaults live in `config/settings.json`. Machine-local overrides may live in ignored `config/local.json`. If `local.json` exists, it is merged over `settings.json`; local values win per key.

Optional environment variables:

- `LLM_POOL_SETTINGS_PATH`: explicit base settings file path.
- `LLM_POOL_LOCAL_SETTINGS_PATH`: explicit local override file path.

Top-level settings can define:

- `service.host`
- `service.port`
- `service.log_level`
- `engine.backend`
- `engine.decoding`
- `engine.fairness`
- `engine.models`

Common model fields:

- `model_path`
- `backend`
- `prompt_format`
- `enable_thinking`
- `reasoning_efforts`
- `reasoning_default`
- `tool_loop_reasoning`
- `recommended_decoding`
- `enabled`
- `replicas`
- `replica_max`
- `target_inflight`
- `modalities`

Backends add their own fields:

- CT2: `device`, `compute_type`
- ExLlamaV3: `exllama_cache_size`, `exllama_cache_quant`, `exllama_gpu_split`, `exllama_tensor_parallel`, `exllama_tp_backend`, batching and queue-size fields
- `llama_cpp`/GGUF in-process: `gguf_n_gpu_layers`, `gguf_n_ctx`, `gguf_flash_attn`, `gguf_type_k`, `gguf_type_v`
- `llama_server`: binary, host, port, library path, context, GPU layers, flash attention, `mmproj`, image token budget, MTP/speculative decoding, reasoning, and extra native args
- vLLM: model id/path, dtype, KV cache, model length, tensor parallelism, multimodal limits, processor kwargs, speculative decoding
- `vllm_serve`: the same vLLM model/runtime fields plus binary path, host, port, library path, environment, API key, timeout, and extra CLI args; `thinking_token_budget_max` advertises a Gemma4 thinking budget sent as vLLM's top-level `thinking_token_budget` request field and requires `--reasoning-parser`; `reasoning_efforts` must use vLLM's `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` values
- `trtllm_serve`: model id/path, sequence and batch limits, absolute KV-cache budget and dtype, chunked prefill, binary path, host, port, library path, environment, TensorRT-LLM config file, reasoning and tool parsers, timeouts, and extra CLI args
- `sglang_serve`: model id/path, context and cache limits, MTP settings, binary path, host, port, library path, environment, reasoning and tool parsers, timeouts, and extra CLI args
- remote OpenAI-compatible: base URL, API key env var, upstream model name, timeout, retry, thinking, prompt-cache opt-in, and provider-specific file settings

Minimal local override example:

```json
{
  "engine": {
    "models": {
      "gemma-4-26b-a4b-it-ud-q5ks-llama-server": {
        "enabled": true
      }
    }
  }
}
```

The base model definition can stay in `settings.json`, while `local.json` only decides what is enabled on a specific machine.

Admin load overrides are temporary. They let a UI adjust supported runtime
knobs before pressing load without editing config files. The live
`load_constraints` object from `GET /v1/admin/models` defines the allowed fields
and constraints.

`replicas` is a common load setting. Managed local servers also accept
`target_inflight`, which sets llm-pool admission and supplies the requested
native concurrency limit. It maps to llama-server `--parallel`, vLLM
`--max-num-seqs`, TensorRT-LLM `max_batch_size`, and SGLang
`--max-running-requests`. Overrides apply only to that load.

![A model's expanded detail panel in the Workbench, exposing runtime load overrides such as max model length, KV cache size and dtype, max image pixels, and speculative-decoding settings before the model is loaded](docs/images/wb-llm-pool-models-detail.png)

*Setting runtime load overrides for a model in the Workbench before loading it.*

TranslateGemma request example:

```json
{
  "model": "translategemma-12b-it-q5-k-m-gguf",
  "input": "Ach, hij is gewoon een ouwe brombeer, maar hij bedoelt het goed.",
  "source_lang_code": "nl",
  "target_lang_code": "en"
}
```

For known-source `prompt_format: "translategemma_template"` requests, put the source text in `input`, include `source_lang_code` and `target_lang_code`, and omit `instructions`.

TranslateGemma mixed-source request example:

```json
{
  "model": "translategemma-12b-it-q5-k-m-gguf",
  "input": "1. De vergadering is verplaatst.\n2. La réunion a été déplacée.\n3. Die Besprechung wurde verschoben.",
  "target_lang_code": "en"
}
```

For mixed-source TranslateGemma input, omit `source_lang_code` or set it to `"auto"` or `"mixed"`. The service keeps the official TranslateGemma structured request format, uses a valid internal source-language fallback, and prepends a short instruction asking the model to detect each segment's source language. This is intended for text that may contain multiple source languages in one request; it is not a separate raw Gemma prompt/tokenizer path.

## Client Fairness

Several services can send work to the same model. Without fairness, one busy
client could keep filling every available place while other clients wait.

Each request may include a stable `fairness_key`, such as:

- `interactive-client`
- `batch-worker`
- `workbench`

Requests with the same key keep their arrival order. Requests without a key
share one anonymous queue. A key's name is only a label; words such as
`interactive` do not grant priority by themselves.

An active slot is one request currently running for a model. If a model has four
slots, fairness behaves like this:

- If only batch requests are waiting, they may use all four slots.
- If an interactive request arrives, running batch requests are not interrupted.
- The interactive request gets the next slot that becomes free.
- If no other key is waiting, batch work may immediately use that slot again.

Fairness only compares clients while they need the same model at the same time.
A client may use all available capacity while nobody else is waiting. When
another client joins under its own key, the first client is not penalized for
the work it completed while it was alone. From then on, the available capacity
is shared according to the configured weights.

The scheduler records how long requests from each key have been running.
Configured weights control the long-term split when several queues stay busy. A
key with weight `2.0` gets about twice as much running time as a key with weight
`1.0`. Requests cannot choose their own weight.

Configure fairness under `engine.fairness`:

```json
{
  "engine": {
    "fairness": {
      "default_weight": 1.0,
      "weights": {
        "interactive-client": 1.0,
        "batch-worker": 1.0,
        "workbench": 1.0
      },
      "soft_max_inflight_per_key": 1,
      "max_pending_per_key": 32,
      "max_pending_per_executor": 128,
      "idle_state_ttl_s": 300
    }
  }
}
```

The settings mean:

| Setting | Meaning |
| --- | --- |
| `default_weight` | Weight for anonymous or unlisted keys. |
| `weights` | Configured weight for known keys. |
| `soft_max_inflight_per_key` | Preferred number of active requests per key while another key waits. It is not a hard limit. |
| `max_pending_per_key` | Hard limit on waiting requests for one key. |
| `max_pending_per_executor` | Hard limit on all waiting requests for one model. |
| `idle_state_ttl_s` | How long the scheduler remembers how much running time a key has used after it has no active or waiting requests. |

When two keys have weight `1.0` and both queues stay busy, they receive roughly
equal running time. This prevents one busy client from pushing every other
client to the back of one shared queue. It is not strict priority.

Queue limits count waiting work, not active requests. Rejections use HTTP `429`
with code `fairness_key_queue_full` or `executor_queue_full`.
`GET /v1/admin/models` shows active and waiting counts per key.

Each key gets a separate share. Keep the set of keys small and stable. See
[client-fairness-notes.md](docs/client-fairness-notes.md) for implementation
details and limitations.

## In-process Backends

These backends run inside the `llm-pool` Python process: CT2, ExLlamaV3, `llama_cpp`/GGUF, and vLLM. Because they share one interpreter, they share one dependency environment: every in-process backend must run on a single set of library versions (PyTorch, CUDA, numpy) that works for all of them. Upgrading one can constrain or break the others. When a backend needs a heavier or conflicting stack, run it as a pool-managed subprocess instead.

Load and unload follow in-process object lifecycle; VRAM is released by Python object cleanup rather than by process exit.

### CT2 (CTranslate2)

The `ct2` backend runs CTranslate2 models in-process. It is single-turn `input` only and text only.

Example:

```json
{
  "engine": {
    "models": {
      "some-ct2-model": {
        "backend": "ct2",
        "model_path": "/models/some-model-ct2",
        "prompt_format": "generic",
        "device": "cuda",
        "compute_type": "int8",
        "enabled": false
      }
    }
  }
}
```

Notes:

- `device` selects the CTranslate2 execution target; `compute_type` selects weight quantization (defaults to `int8`).
- `decoding.beam_size` is honored by CT2; most other backends accept but ignore it.

### ExLlamaV3

The `exllamav3` backend runs ExLlamaV3 quantized models in-process. It is single-turn `input` only.

Example:

```json
{
  "engine": {
    "models": {
      "some-exl3-model": {
        "backend": "exllamav3",
        "model_path": "/models/some-model-exl3",
        "prompt_format": "generic",
        "exllama_cache_size": 8192,
        "exllama_cache_quant": null,
        "enabled": false
      }
    }
  }
}
```

Notes:

- `exllama_cache_size` sets the cache token budget; `exllama_cache_quant` selects cache quantization.
- `exllama_gpu_split`, `exllama_tensor_parallel`, and `exllama_tp_backend` control multi-GPU placement.
- `exllama_max_batch_size`, `exllama_max_chunk_size`, `exllama_max_q_size`, and `exllama_max_rq_tokens` tune batching and queue sizes.

### llama_cpp (in-process GGUF)

The `llama_cpp` backend runs GGUF models in-process through `llama-cpp-python`. It supports text-only multi-turn for selected prompt formats (`generic`, `mistral_template`, `qwen3_template`, `gemma4_template`) and does not accept image input. For GGUF vision, use the pool-managed `llama_server` backend instead.

Example:

```json
{
  "engine": {
    "models": {
      "some-gguf-model": {
        "backend": "llama_cpp",
        "model_path": "/models/some-model.gguf",
        "prompt_format": "gemma4_template",
        "gguf_n_gpu_layers": -1,
        "gguf_n_ctx": 4096,
        "gguf_flash_attn": "auto",
        "enabled": false
      }
    }
  }
}
```

Notes:

- `gguf_n_gpu_layers` offloads layers to GPU; `-1` offloads all.
- `gguf_n_ctx` sets the context window.
- `gguf_flash_attn`, `gguf_type_k`, and `gguf_type_v` tune flash attention and KV cache types.

### vLLM

The `vllm` backend runs vLLM in-process through `AsyncLLMEngine` on a dedicated event-loop thread. It does not start a separate `vllm serve` process.

Example:

```json
{
  "engine": {
    "models": {
      "qwen2.5-vl-3b": {
        "backend": "vllm",
        "model_path": null,
        "prompt_format": "generic",
        "modalities": ["text", "image"],
        "vllm_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "vllm_dtype": "bfloat16",
        "vllm_gpu_memory_utilization": 0.01,
        "vllm_kv_cache_memory_bytes": 1073741824,
        "vllm_max_model_len": 12288,
        "vllm_limit_mm_per_prompt": {
          "image": 1
        },
        "vllm_mm_processor_kwargs": {
          "max_pixels": 4014080
        },
        "enabled": false
      }
    }
  }
}
```

Notes:

- `vllm_model` is the Hugging Face model id or local path used by vLLM.
- `model_path` is not required for vLLM.
- `vllm_max_model_len` must cover text tokens plus image tokens.
- Prefer a very low `vllm_gpu_memory_utilization` and set `vllm_kv_cache_memory_bytes` explicitly, so vLLM does not reserve most free VRAM just because it is available.
- `vllm_kv_cache_memory_bytes`, when set, manually controls KV cache size and takes precedence over sizing derived from `vllm_gpu_memory_utilization`.
- `vllm_limit_mm_per_prompt` caps multimodal items per request.
- `vllm_mm_processor_kwargs` is passed through to the model processor. For some vision models this is where image token budgets are bounded.
- vLLM speculative decoding fields are wired to `speculative_config`.
- vLLM dependencies are heavy and imported lazily only when a vLLM model is loaded.

Blackwell runtime note:

- On Blackwell GPUs with an older CUDA toolkit, flashinfer's JIT sampler may target an unsupported architecture. The backend sets `VLLM_USE_FLASHINFER_SAMPLER=0` by default before importing vLLM, unless the environment already sets it.

## Pool-managed Backends

These backends run as local subprocesses that the pool starts, supervises, and stops: `llama_server`, `vllm_serve`, `trtllm_serve`, and `sglang_serve`. Each has its own dependency stack, so its native libraries and CUDA toolkit stay isolated from the pool's environment — `*_library_path` is prepended to the subprocess `LD_LIBRARY_PATH`. Unloading terminates the process, so VRAM is released by process exit.

### llama_server

The `llama_server` backend starts a native `llama-server` subprocess for a configured model, waits for its health endpoint, and forwards requests through its OpenAI-compatible chat API. Unloading the model stops the subprocess and frees its VRAM.

Example definition:

```json
{
  "engine": {
    "models": {
      "gemma-4-26b-a4b-it-ud-q5ks-llama-server": {
        "backend": "llama_server",
        "model_path": "/models/gemma-4-26B-A4B-it-UD-Q5_K_S.gguf",
        "prompt_format": "gemma4_template",
        "modalities": ["text", "image"],
        "enable_thinking": false,
        "llama_server_binary": "/opt/llama.cpp/bin/llama-server",
        "llama_server_library_path": [
          "/opt/llama.cpp/lib"
        ],
        "llama_server_n_ctx": 4096,
        "llama_server_n_gpu_layers": "-1",
        "llama_server_flash_attn": "on",
        "llama_server_mmproj_path": "/models/mmproj-model-f16.gguf",
        "llama_server_image_max_tokens": 512,
        "llama_server_draft_model_path": "/models/gemma-4-26B-A4B-it-UD-Q5_K_S.gguf",
        "llama_server_spec_type": "draft",
        "llama_server_spec_draft_n_max": 5,
        "llama_server_spec_draft_p_min": 0.1,
        "llama_server_spec_draft_ngl": "-1",
        "llama_server_reasoning": "none",
        "replicas": 1,
        "replica_max": 1,
        "target_inflight": 1,
        "enabled": false
      }
    }
  }
}
```

Notes:

- `model_path`, `llama_server_binary`, `llama_server_mmproj_path`, draft model path, host, port, library path, and extra args can only be changed in configuration files.
- `llama_server_library_path` is prepended to `LD_LIBRARY_PATH` for the subprocess. Use it when the native `llama-server` build needs CUDA or GGML libraries outside the default dynamic linker path.
- `llama_server_mmproj_path` enables vision for GGUF models that require a multimodal projector.
- `target_inflight` maps to llama-server `--parallel`.
- `llama_server_image_max_tokens` maps to upstream `--image-max-tokens`. It caps the per-image dynamic-resolution token budget. It affects prompt/context pressure, not loaded model weight VRAM directly.
- `llama_server_spec_type`, `llama_server_spec_draft_n_max`, `llama_server_spec_draft_p_min`, and `llama_server_spec_draft_ngl` map to llama.cpp speculative/MTP flags.
- `llama_server_spec_draft_n_max` is constrained to `1..6` by the admin API.
- `llama_server_spec_draft_p_min` is constrained to `0..1`. It is a draft acceptance/early-stop probability threshold, not a determinism switch.
- Live admin overrides currently include `llama_server_n_ctx`, `llama_server_image_max_tokens`, `llama_server_spec_type`, `llama_server_spec_draft_n_max`, and `llama_server_spec_draft_p_min`.

### vllm_serve

The `vllm_serve` backend starts a local `vllm serve` subprocess for a configured model, waits for `/v1/models`, and forwards requests through vLLM's OpenAI-compatible chat endpoint. Unloading the model terminates that subprocess and frees its VRAM.

Use this backend when the model works well through upstream `vllm serve`, or when its vLLM/PyTorch/CUDA dependency stack should be isolated from the `llm-pool` process.

Example:

```json
{
  "engine": {
    "models": {
      "gemma4-nvfp4-vllm-serve": {
        "backend": "vllm_serve",
        "model_path": null,
        "prompt_format": "generic",
        "target_inflight": 4,
        "modalities": ["text", "image"],
        "vllm_model": "/models/nvidia/Gemma-4-26B-A4B-NVFP4",
        "vllm_dtype": "auto",
        "vllm_gpu_memory_utilization": 0.01,
        "vllm_kv_cache_memory_bytes": 2147483648,
        "vllm_max_model_len": 20480,
        "vllm_limit_mm_per_prompt": {
          "image": 1
        },
        "vllm_mm_processor_kwargs": {
          "max_pixels": 4014080
        },
        "vllm_speculative_method": "mtp",
        "vllm_speculative_model": "google/gemma-4-26B-A4B-it-assistant",
        "vllm_num_speculative_tokens": 8,
        "vllm_serve_binary": "/opt/vllm/bin/vllm",
        "vllm_serve_library_path": [
          "/opt/cuda/lib64"
        ],
        "vllm_serve_env": {
          "VLLM_USE_FLASHINFER_SAMPLER": "0"
        },
        "enabled": false
      }
    }
  }
}
```

Notes:

- `vllm_model` is the Hugging Face model id or local target-model path passed to `vllm serve`.
- `model_path` is not required for `vllm_serve`.
- `vllm_*` fields map to vLLM engine arguments; `vllm_serve_*` fields control the subprocess, HTTP route, environment, and CLI extras.
- `vllm_serve` forwards `temperature`, `top_k`, `top_p`, `max_tokens`, and `stop` to the upstream Chat Completions endpoint.
- With `stream: true`, `vllm_serve` forwards upstream Chat Completions SSE deltas immediately. Closing the pool response aborts the upstream request.
- `vllm_serve_timeout_s` is an idle timeout between streaming chunks. For non-streaming requests it effectively bounds the complete upstream response because vLLM sends the response after generation finishes.
- Prefer a very low `vllm_gpu_memory_utilization` and set `vllm_kv_cache_memory_bytes` explicitly, so `vllm serve` does not reserve most free VRAM just because it is available.
- `vllm_speculative_method`, `vllm_speculative_model`, `vllm_speculative_moe_backend`, `vllm_speculative_attention_backend`, and `vllm_num_speculative_tokens` are serialized into `--speculative-config`.
- For Gemma 4 MTP, `vllm_speculative_method: "mtp"` means `vllm_speculative_model` is the Gemma 4 assistant checkpoint passed through vLLM's `model` key; it is not generic `method: "draft_model"` speculation.
- For Qwen 3.6 NVFP4 MTP, `vllm_speculative_method: "mtp"` uses the target model's own MTP path; configure the speculative MoE and attention backends instead of a separate draft-model checkpoint.
- For Muse Glimmer 1.5, set `vllm_speculative_method` to `dflash` and `vllm_speculative_model` to the matching DFlash-2 assistant checkpoint. The profile requests 15 draft tokens per step.
- Choose a compatible checkpoint for each speculative method (`draft_model`, `mlp_speculator`, `mtp` or `dflash`).
- For MTP, start `vllm_num_speculative_tokens` at 1 and tune it separately from llama.cpp's `--spec-draft-n-max`. The Gemma 4 example above uses 8.
- The directory containing `vllm_serve_binary` is prepended to `PATH`, so subprocess helpers use the same isolated runtime.
- `vllm_serve_library_path` is prepended to `LD_LIBRARY_PATH` for the subprocess.
- `vllm_serve_extra_args` is an escape hatch for upstream CLI flags that are model-specific but should still live in config.
- Do not set `--max-num-seqs` in `vllm_serve_extra_args`; `target_inflight` owns it.
- `target_inflight` maps to vLLM `--max-num-seqs`. The KV-cache budget and request lengths still determine whether all configured sequences fit at once.
- Keep `target_inflight` small for single-user Workbench models. A large vLLM sequence limit can cause broad CUDA graph capture sizes that reserve more VRAM than the explicit KV-cache budget suggests.
- `vllm_kv_cache_dtype` sets the cache precision independently of the model weights. Check that the model, GPU and attention backend support the selected format, especially `nvfp4`.
- Live admin overrides currently include `target_inflight`, `vllm_max_model_len`, `vllm_kv_cache_dtype`, `vllm_kv_cache_memory_bytes`, `vllm_max_pixels`, `vllm_speculative_method`, `vllm_speculative_model`, `vllm_speculative_moe_backend`, `vllm_speculative_attention_backend`, and `vllm_num_speculative_tokens`.
- vLLM sleep mode is not used; load and unload start and stop the subprocess.

Qwen 3.6 NVFP4 through `vllm_serve` currently needs an upstream vLLM build with the relevant Qwen 3.5/3.6, ModelOpt, MTP, and backend support. The local config keeps that runtime isolated by pointing `vllm_serve_binary` at that separate executable and by passing the required CUDA library directories through `vllm_serve_library_path`.

Example Qwen 3.6 definition:

```json
{
  "engine": {
    "models": {
      "qwen3.6-35b-a3b-nvfp4-vllm-serve": {
        "backend": "vllm_serve",
        "model_path": null,
        "prompt_format": "qwen3_template",
        "enable_thinking": false,
        "modalities": ["text", "image"],
        "vllm_model": "/models/nvidia/Qwen3.6-35B-A3B-NVFP4",
        "vllm_dtype": "auto",
        "vllm_gpu_memory_utilization": 0.01,
        "vllm_kv_cache_memory_bytes": 1073741824,
        "vllm_kv_cache_dtype": "fp8",
        "vllm_max_model_len": 8192,
        "vllm_trust_remote_code": true,
        "vllm_limit_mm_per_prompt": {
          "image": 1
        },
        "vllm_mm_processor_kwargs": {
          "max_pixels": 4014080
        },
        "vllm_speculative_method": "mtp",
        "vllm_speculative_moe_backend": "triton",
        "vllm_speculative_attention_backend": "triton_attn",
        "vllm_num_speculative_tokens": 1,
        "vllm_serve_binary": "/opt/vllm-qwen/bin/vllm",
        "vllm_serve_start_timeout_s": 900.0,
        "vllm_serve_library_path": [
          "/opt/vllm-qwen/lib/python3.12/site-packages/nvidia/cu13/lib",
          "/opt/vllm-qwen/lib/python3.12/site-packages/nvidia/cublas/lib"
        ],
        "vllm_serve_env": {
          "VLLM_USE_FLASHINFER_SAMPLER": "0",
          "VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER": "0"
        },
        "vllm_serve_extra_args": [
          "--quantization",
          "modelopt",
          "--attention-backend",
          "triton_attn",
          "--moe-backend",
          "marlin",
          "--load-format",
          "fastsafetensors",
          "--max-num-batched-tokens",
          "2048",
          "--reasoning-parser",
          "qwen3",
          "--default-chat-template-kwargs",
          "{\"enable_thinking\": false}",
          "--linear-backend",
          "cutlass"
        ],
        "enabled": false
      }
    }
  }
}
```

The example shows a short `vllm_serve_library_path`; production configs may need every CUDA library directory from that isolated vLLM environment.

### trtllm_serve

The `trtllm_serve` backend starts a local `trtllm-serve` subprocess, waits for its health endpoint, and forwards requests through its OpenAI-compatible chat endpoint. Unloading stops the process group and frees its VRAM.

Example:

```json
{
  "engine": {
    "models": {
      "gemma4-nvfp4-trtllm": {
        "backend": "trtllm_serve",
        "model_path": null,
        "prompt_format": "gemma4_template",
        "enable_thinking": false,
        "target_inflight": 4,
        "modalities": ["text", "image"],
        "trtllm_model": "/models/nvidia/Gemma-4-26B-A4B-NVFP4",
        "trtllm_serve_binary": "/opt/tensorrt-llm/bin/trtllm-serve",
        "trtllm_serve_library_path": [
          "/opt/openmpi/lib",
          "/opt/cuda/lib64"
        ],
        "trtllm_serve_env": {
          "CUDA_HOME": "/opt/cuda",
          "MAX_JOBS": "4",
          "FLASHINFER_NVCC_THREADS": "1",
          "CMAKE_BUILD_PARALLEL_LEVEL": "4",
          "TORCHINDUCTOR_COMPILE_THREADS": "4"
        },
        "trtllm_serve_config_path": "/etc/llm-pool/trtllm/gemma4.yaml",
        "trtllm_max_seq_len": 20480,
        "trtllm_kv_cache_memory_bytes": 8589934592,
        "trtllm_max_num_tokens": 8192,
        "trtllm_enable_chunked_prefill": false,
        "trtllm_kv_cache_dtype": "fp8",
        "trtllm_serve_start_timeout_s": 900.0,
        "trtllm_serve_stop_timeout_s": 60.0,
        "trtllm_serve_reasoning_parser": "gemma4",
        "trtllm_serve_tool_parser": "gemma4",
        "enabled": false
      }
    }
  }
}
```

Notes:

- `trtllm_model` is the model id, local checkpoint path, or TensorRT engine path passed to `trtllm-serve`; `model_path` is not required.
- `trtllm_serve_config_path` names a base YAML file. llm-pool merges effective load settings into a temporary YAML and passes that file as `--config`; the source file is unchanged. Explicit CLI arguments take precedence over YAML values.
- The admin load body can override `replicas`, `target_inflight`, sequence length, absolute KV-cache bytes, scheduled-token budget, chunked prefill, and KV-cache dtype. The target model, executable, library paths, environment, base YAML, parser names, and extra CLI arguments stay in the model definition.
- TensorRT-LLM applies the lower of its absolute KV-cache byte limit and `free_gpu_memory_fraction`. Keep the fraction high enough to be a safety ceiling when the absolute value should control allocation.
- `target_inflight` also sets TensorRT-LLM `max_batch_size`. The token and KV-cache limits still determine whether that many requests fit at once.
- Do not set `max_batch_size` in the base YAML or extra CLI arguments; `target_inflight` owns it.
- Compiler limits in `trtllm_serve_env` bound cold JIT compilation. Cached kernels normally avoid that work on later starts, but upgrades and new kernel variants may compile again.

The checked-in Gemma 4 NVFP4 definition is disabled by default.

See [TensorRT-LLM Serve Backend Notes](docs/trtllm-serve-backend.md) for the complete setting map, validated runtime, MTP status, and operational limits.

### sglang_serve

The `sglang_serve` backend starts a local `sglang serve` subprocess and forwards
requests through its OpenAI-compatible chat endpoint. Its load controls cover
context length, GPU memory fraction, KV-cache token capacity and dtype, chunked
prefill, and MTP. `target_inflight` maps to SGLang
`--max-running-requests`. Model paths, quantization backends, parsers, binaries,
and environment settings remain in the model definition.

## Remote Backends

These backends run entirely off-box: the pool loads no weights and runs no local runtime; it only needs network access and an API key. Remote models use the same public model contract but call an upstream API. `openai_remote` uses Chat Completions; `anthropic_remote` uses Anthropic's native Messages API.

Example:

```json
{
  "engine": {
    "models": {
      "frontier-large": {
        "backend": "openai_remote",
        "model_path": null,
        "remote_api_kind": "chat_completions",
        "remote_base_url": "https://api.example.com/v1",
        "remote_api_key_env": "EXAMPLE_API_KEY",
        "remote_model": "provider-model",
        "remote_timeout_s": 120,
        "remote_health_check": "config_only",
        "remote_max_retries": 0,
        "remote_thinking": "disabled",
        "target_inflight": 1,
        "enabled": false
      }
    }
  }
}
```

Anthropic text example:

```json
{
  "backend": "anthropic_remote",
  "remote_api_kind": "messages",
  "remote_base_url": "https://api.anthropic.com/v1",
  "remote_api_key_env": "ANTHROPIC_API_KEY",
  "remote_model": "claude-sonnet-5-5",
  "remote_timeout_s": 600,
  "remote_health_check": "config_only",
  "remote_max_retries": 0,
  "remote_thinking": "disabled",
  "target_inflight": 1,
  "modalities": ["text"],
  "enabled": false
}
```

Notes:

- the API key is read from the environment variable named by `remote_api_key_env`
- callers must set `allow_remote: true`
- `target_inflight` controls local submission concurrency, not upstream provider capacity
- `remote_thinking` controls provider-specific thinking behavior when the selected backend supports it
- `remote_prompt_cache_key_enabled` opts a model into forwarding request-level `prompt_cache_key` values
- remote calls may incur provider costs; this repo currently provides a request-level allow gate, not a full cost ledger

### OpenAI-compatible streaming

With `stream: true`, `openai_remote` sends `stream_options.include_usage: true`
to the configured Chat Completions endpoint. The provider must support SSE.
The pool forwards `delta.content` and `delta.reasoning_content` separately.
It assembles tool fragments by index and requires a finish reason and
`[DONE]` before completing the response. Usage can arrive in the last
choice or in a separate chunk with empty `choices`. Missing counts stay unset.

Use a direct HTTPS endpoint. The streaming connection verifies TLS and
does not follow redirects. If the endpoint requires an environment proxy,
streaming fails with `upstream_proxy_unsupported`. The pool never resubmits
a failed stream as a JSON request. `stream: false` keeps the JSON path.

`remote_timeout_s` limits idle socket waits. Cancellation can interrupt
the wait for response headers or the next chunk. An in-progress connection
setup or file extraction request can take until its timeout to return.

### Anthropic Messages API

`anthropic_remote` sends native `POST /v1/messages` requests with bearer
authentication and pins Anthropic API version `2026-10-21`. The adapter maps
`instructions` to the top-level `system` field, omits that field without
`instructions`, and keeps `user` and `assistant` turns in `messages`. See Anthropic's [Messages API reference](https://platform.claude.com/docs/en/api/messages/create).

V1 requires `remote_model: "claude-sonnet-5-5"` and `remote_thinking: "disabled"`.
The adapter sends the `thinking: {"type": "between_tools"}` setting for Sonnet
5.5. Clients can use the default or disabled thinking mode.

The adapter exposes provider token usage through the normal engine metrics. It
adds `input_tokens`, `cache_creation_input_tokens`, and
`cache_read_input_tokens` for `engine_prompt_tokens`; cache reads are also
reported separately as `engine_cached_prompt_tokens`. Safe `request-id` and
`anthropic-ratelimit-*` response headers are retained in upstream metadata.

A refusal completes with finish reason `refusal` and may have empty output text.
Read the refusal details from `metadata.upstream_response.stop_details` when
Anthropic supplies them.

Current V1 limits:

- text input only; image, audio, direct PDF/file input, tools, and structured output are rejected
- explicit sampling overrides are logged as ignored for the pinned API version
- `stream: true` uses the pool's buffered fallback, so no event is emitted until the upstream response completes
- prompt-cache control blocks and request-level `prompt_cache_key` forwarding are not implemented
- `remote_max_retries` must remain `0`. The pool maps rate limits to HTTP 429 and provider overloads to HTTP 502.

### Remote prompt caching

`prompt_cache_key` is a cache-affinity hint, not server-side conversation state. Clients must still send the complete relevant `messages` history on every Chat Completions request. Reusing one stable key and preserving an unchanged message prefix can improve cache-hit rates when the provider supports prompt caching.

Prompt-cache forwarding is disabled by default because OpenAI-compatible APIs do not all accept the same cache fields. Enable it per model:

```json
{
  "remote_prompt_cache_key_enabled": true
}
```

The client can then include a stable key:

```json
{
  "model": "frontier-large",
  "prompt_cache_key": "chat-session-7f24c8",
  "messages": [
    { "role": "user", "content": "Remember that my preferred language is Dutch." },
    { "role": "assistant", "content": "Understood." },
    { "role": "user", "content": "What is my preferred language?" }
  ],
  "allow_remote": true
}
```

Cache keys should be opaque and unique per conversation or task. Do not put usernames, email addresses, document names, or other identifying data in them.

The Kimi K2.6 model definition enables this option. Moonshot recommends `prompt_cache_key` for multi-turn agents and returns cache usage as `usage.cached_tokens`; see its [Chat Completions API reference](https://platform.kimi.ai/docs/api/chat). `llm-pool` exposes that value as `metrics.engine_cached_prompt_tokens`. The current Workbench chat client keeps one random key for the in-memory conversation, replaces it when the user clears the chat, and shows reported input and cached token counts.

The `deepseek-flash` model uses DeepSeek's automatic prefix cache. It does not forward `prompt_cache_key`. Keep the beginning of repeated prompts unchanged to allow cache hits. DeepSeek reports hits as `usage.prompt_cache_hit_tokens`, which `llm-pool` also exposes as `metrics.engine_cached_prompt_tokens`.

Current limits and possible optimizations:

| Current limit | Effect | Possible optimization |
| --- | --- | --- |
| The upstream provider controls cache admission, retention, and eviction. | A stable prefix allows cache hits but does not guarantee them. | Keep system prompts and earlier messages byte-stable. Monitor `engine_cached_prompt_tokens` instead of assuming a hit. |
| The complete relevant history is still sent and still counts toward the context window. Cached input may be cheaper, but it is not free. | Long conversations continue to grow in request size and cost. | Add explicit history trimming or summarization after a configurable token threshold. This trades detail for lower input use. |
| Cached-token extraction reads Moonshot's `usage.cached_tokens` and DeepSeek's `usage.prompt_cache_hit_tokens`. | Providers that report cache usage in another response shape return `engine_cached_prompt_tokens: null`. | Add a documented usage adapter when another provider and response shape are configured. |
| `files_extract` uploads and extracts every file item present in the submitted history on each request. | Repeated document questions add file-API work, and the extracted text remains model input. | Add a bounded extracted-content cache keyed by a file digest. It needs explicit size, lifetime, deletion, and user-isolation rules. Prompt caching or history compaction is still required to reduce model-input cost. |

### Remote file input

OpenAI supports files directly in Chat Completions as `type: "file"` content items with inline `file_data`. Configure that route as:

```json
{
  "remote_file_mode": "chat_completions_inline"
}
```

See the [OpenAI file-input guide](https://developers.openai.com/api/docs/guides/file-inputs) for its supported formats and limits.

Moonshot exposes an OpenAI-style API, but its native file-based question-answering flow is different. The client must upload the file to `/v1/files`, retrieve the provider-formatted content from `/v1/files/{file_id}/content`, and add that content to the Chat Completions request. Configure that route as:

```json
{
  "remote_file_mode": "files_extract",
  "remote_file_purpose": "file-extract"
}
```

`llm-pool` performs those steps and makes a best-effort deletion of the temporary upstream file after extraction. See Moonshot's [file-based Q&A guide](https://platform.kimi.ai/docs/guide/use-kimi-api-for-file-based-qa) and [Files API reference](https://platform.kimi.ai/docs/api/files-upload).

An “OpenAI-compatible” API does not necessarily support Chat Completions file items, the Files API, or the Responses API. Many providers implement only core Chat Completions. File handling must therefore be selected per remote model:

| `remote_file_mode` | Upstream handling |
| --- | --- |
| omitted | File input is disabled and `capabilities.file_inputs` is `false`. |
| `chat_completions_inline` | The original `file` item and base64 data URL are sent in Chat Completions. |
| `files_extract` | The file is uploaded, extracted through the provider's Files API, and added to Chat Completions as provider-formatted text. `remote_file_purpose` is required. |

This adapter does not parse PDF, DOCX, or other documents locally and does not silently fall back to a different route. Supported file types, size limits, retention behavior, and extraction quality remain provider-specific. The current `openai_remote` adapter uses Chat Completions; it does not call the Responses API.

## Replicas

- clients send only the public model id from config
- a public model id may map to multiple identical loaded runtime replicas
- `/v1/models` returns public model ids, not internal replica ids
- `/v1/admin/models` returns one aggregate row per public model id
- `replicas` is the default loaded replica count
- `replica_max` is the maximum allowed replica count
- replicas are for identical runtime instances only
- different context sizes, cache settings, quantizations, or backend flags should use different model ids

## Timing Metrics

The response `metrics` payload uses nested timers:

- `backend_inference_wall_ms`: time spent inside the backend adapter call
- `engine_total_wall_ms`: backend inference plus scheduler and engine work
- `pool_total_wall_ms`: total time spent inside the HTTP request handler

Additional fields may include:

- `engine_queue_wait_ms`
- `engine_tokenize_ms`
- `gpu_time_to_first_token_ms`
- `gpu_generate_total_ms`
- `gpu_decode_after_first_token_ms`
- `engine_prompt_tokens`
- `engine_cached_prompt_tokens`
- `engine_output_tokens`
- `engine_context_window`
- `engine_tokens_per_second`
- `engine_outside_backend_wall_ms`

Some fields are backend-dependent and may be `null`.

`engine_cached_prompt_tokens` is the cached subset of `engine_prompt_tokens` reported by the upstream provider. It is not an additional token count.

`engine_tokens_per_second` is generated output tokens divided by the measured generation wall time available to the pool. For vision requests, backend image/prompt processing and warmup behavior can strongly affect apparent throughput.

## Local Benchmark Snapshot

The following is a local observation, not a portable benchmark claim.

Hardware:

- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB VRAM
- GPU power limit: 300 W for all benchmark results in this section
- Driver/CUDA reported by `nvidia-smi`: 580.126.09 / CUDA 13.0
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 32 threads
- RAM: 63,405,352 kB `MemTotal` reported, about 60.5 GiB

On repeated image caption/OCR-style prompts with local vision models:

- NVIDIA NVFP4 in-process vLLM version before MTP tuning: about 175 tok/s observed
- Unsloth UD-Q5_K_S GGUF through managed `llama_server` with MTP tuning: 400+ tok/s observed after warmup
- NVIDIA NVFP4 through managed `vllm_serve` with Gemma 4 assistant MTP: 430+ tok/s observed after warmup on the document-structure OCR prompt below
- Qwen 3.6 35B A3B NVFP4 through managed `vllm_serve` with MTP: around 500 tok/s observed with `vllm_num_speculative_tokens: 8`; other speculative-token values were not tested

These measurements cover two managed local vision paths: `llama_server` for GGUF and fast loading, and `vllm_serve` for high warm throughput when its heavier load cost is acceptable. No TensorRT-LLM throughput result is included in this snapshot.

Local `vllm_serve` MTP sweep for `gemma-4-26b-a4b-it-nvidia-nvfp4-vllm-serve`:

| `vllm_num_speculative_tokens` | Warm repeated-prompt observation |
| --- | --- |
| `1` | about 220 tok/s |
| `2` | about 290 tok/s |
| `4` | about 377 tok/s |
| `6` | about 420-425 tok/s |
| `8` | usually 430+ tok/s, with spikes around 439 tok/s |
| `9` | about 420-451 tok/s, with larger variation |

The configured local default for this `vllm_serve` model is `8`: it keeps most of the measured gain while avoiding the larger variance observed at `9`.

Document-structure OCR benchmark prompt:

- prompt file: [docs/document-structure-ocr-benchmark-prompt.txt](docs/document-structure-ocr-benchmark-prompt.txt)
- use a fixed image across runs
- compare first-run and warm-cache timings separately
- suggested decoding: `temperature: 0`, `top_k: 1`, `max_tokens: 2048`

MTP performance was strongly workload-dependent in warm, single-request checks
at `temperature: 0` directly against the managed vLLM servers:

| Workload | E4B without MTP | E4B with MTP depth `4` | 26B A4B without MTP | 26B A4B with MTP depth `8` |
| --- | ---: | ---: | ---: | ---: |
| 200-word story | about 202 tok/s | about 193 tok/s | about 170 tok/s | about 143 tok/s |
| 524-word page translation | about 204-205 tok/s | about 271 tok/s | about 172-173 tok/s | about 330-333 tok/s |

The page source contained about 1,258 prompt tokens and produced about 1,380
output tokens. Four concurrent copies reached about 1,056-1,058 aggregate tok/s
on E4B and about 1,111-1,187 aggregate tok/s on 26B A4B. MTP accelerated the
predictable translation output but slowed the less predictable creative prompt.

## Development

Basic local setup:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8011
```

Heavy backend dependencies are loaded lazily. Install the dependencies for the backends you intend to run:

- CT2 for `ct2`
- ExLlamaV3 for `exllamav3`
- `llama-cpp-python` for in-process `llama_cpp`
- a native `llama-server` binary for `llama_server`
- vLLM and its CUDA/PyTorch stack for `vllm`
- a `vllm` executable and matching CUDA/PyTorch environment for `vllm_serve`
- a `trtllm-serve` executable and matching CUDA/OpenMPI environment for `trtllm_serve`
- an `sglang` executable and matching CUDA/PyTorch environment for `sglang_serve`

## Tests

Run the full unit test suite:

```bash
python3 -m unittest discover -s tests
```

Useful targeted checks while editing runtime loading:

```bash
python3 -m unittest \
  tests.test_config \
  tests.test_engine_router \
  tests.test_engine_llama_server \
  tests.test_engine_sglang_serve \
  tests.test_engine_trtllm_serve \
  tests.test_engine_vllm_serve
```

## Deployment Notes

`deploy/systemd/` contains user-service helper scripts and notes for running the service under systemd.

Current deployment shape:

- user-level service management
- optional env file for secrets and runtime environment variables
- helper scripts for stop/restart flows
- service health checks against `/v1/models`

See [deploy/systemd/README.md](deploy/systemd/README.md).

## Upstream Projects

`llm-pool` uses these upstream projects:

- FastAPI
- Uvicorn
- Pydantic
- CTranslate2
- Transformers
- PyTorch
- ExLlamaV3
- llama-cpp-python
- llama.cpp
- NVIDIA TensorRT-LLM
- vLLM

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
