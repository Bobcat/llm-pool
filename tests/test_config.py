from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import DEFAULT_SETTINGS_PATH
from app.config import load_settings


class ConfigTests(unittest.TestCase):
    def test_catalog_profiles_have_explicit_non_stub_backends(self) -> None:
        engine = json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))["engine"]
        self.assertNotIn("backend", engine)
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, LLM_POOL_LOCAL_SETTINGS_PATH=str(Path(tmpdir) / "missing.json")
        ):
            base = load_settings(DEFAULT_SETTINGS_PATH).engine.models
        self.assertEqual(set(base), set(engine["models"]))
        merged = load_settings(DEFAULT_SETTINGS_PATH).engine.models
        for catalog, models in (("base", base), ("merged", merged)):
            for name, model in models.items():
                with self.subTest(catalog=catalog, model=name):
                    self.assertIsNotNone(model.backend)
                    self.assertNotEqual(model.backend, "stub")

    def test_default_settings_include_sglang_gemma4_model(self) -> None:
        settings = load_settings()
        model = settings.engine.models[
            "gemma-4-26b-a4b-it-nvidia-nvfp4-sglang-serve"
        ]

        self.assertEqual(model.backend, "sglang_serve")
        self.assertEqual(model.sglang_context_length, 20480)
        self.assertEqual(model.sglang_mem_fraction_static, 0.35)
        self.assertEqual(model.sglang_max_total_tokens, 20480)
        self.assertEqual(model.sglang_kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(model.sglang_speculative_algorithm, "NEXTN")
        self.assertEqual(
            model.sglang_speculative_draft_model,
            "google/gemma-4-26B-A4B-it-assistant",
        )
        self.assertEqual(dict(model.sglang_serve_env)["MAX_JOBS"], "4")
        self.assertFalse(model.enabled)

    def test_on_demand_tool_models_have_profiles_without_local_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, LLM_POOL_LOCAL_SETTINGS_PATH=str(Path(tmpdir) / "missing.json")
        ):
            settings = load_settings(DEFAULT_SETTINGS_PATH)

        for name in (
            "nemotron-3.5-lightning-30b-a3b-nvfp4-vllm-serve",
            "muse-glimmer-30b-nvfp4-vllm-serve",
            "muse-glimmer-1.5-30b-nvfp4-vllm-serve",
            "inkling-2-mini-vllm-serve",
            "qwen4-35b-a3b-nvfp4",
        ):
            with self.subTest(name=name):
                model = settings.engine.models[name]
                self.assertFalse(model.enabled)
                self.assertEqual(model.backend, "vllm_serve")
                self.assertTrue(model.vllm_model)
                self.assertEqual(model.max_output_tokens, 8192)
                self.assertEqual(model.vllm_max_model_len, 32768)
                self.assertEqual(model.target_inflight, 6)
                self.assertFalse(model.vllm_trust_remote_code)
                self.assertIn("--enable-auto-tool-choice", model.vllm_serve_extra_args)
                self.assertIn("--tool-call-parser", model.vllm_serve_extra_args)
                self.assertNotIn("--max-num-seqs", model.vllm_serve_extra_args)

    def test_only_the_tested_gemma_profile_omits_tool_loop_reasoning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            os.environ, LLM_POOL_LOCAL_SETTINGS_PATH=str(Path(tmpdir) / "missing.json")
        ):
            models = load_settings(DEFAULT_SETTINGS_PATH).engine.models
        overrides = {name: m.tool_loop_reasoning for name, m in models.items() if m.tool_loop_reasoning != "always"}
        self.assertEqual(overrides, {"gemma-4-26b-a4b-it-nvidia-nvfp4-vllm-serve": "never"})

    def test_validate_recommended_decoding_and_reasoning_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            for fields in (
                {"reasoning_default": "not-listed"},
                {"tool_loop_reasoning": "sometimes"},
                {"tool_loop_reasoning": None},
                {"tool_loop_reasoning": False},
                {"max_output_tokens": True},
                {"max_output_tokens": 0},
                {"max_output_tokens": 8193},
                {"backend": "openai_remote", "max_output_tokens": 8192},
                {"backend": "llama_server", "max_output_tokens": 8192},
                {"remote_fixed_sampling": True},
                {"recommended_decoding": {"high": {"top_k": 10}}},
                {"recommended_decoding": {"default": {"max_tokens": 4000}}},
                {"recommended_decoding": {"default": {"top_k": True}}},
                {"recommended_decoding": {"off": {"min_p": 1.1}}},
                {"recommended_decoding": {"default": {"repetition_penalty": 0}}},
                {"recommended_decoding": {"default": {"temperature": None}}},
                {"backend": "openai_remote", "recommended_decoding": {"default": {"top_k": 10}}},
                {"backend": "llama_server", "recommended_decoding": {"default": {"temperature": 1}}},
            ):
                model = {"model_path": "/model", "backend": "vllm_serve", "reasoning_efforts": ["none", "low"], **fields}
                path.write_text(json.dumps({"engine": {"models": {"chat": model}}}))
                with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "engine.models.chat"):
                    load_settings(path)

    def test_default_settings_leave_deepseek_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            previous_local_env = os.environ.get("LLM_POOL_LOCAL_SETTINGS_PATH")
            os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = str(
                Path(tmpdir) / "missing-local.json"
            )
            try:
                settings = load_settings(DEFAULT_SETTINGS_PATH)
            finally:
                if previous_local_env is None:
                    os.environ.pop("LLM_POOL_LOCAL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = previous_local_env

        self.assertFalse(settings.engine.models["deepseek-flash"].enabled)

    def test_load_settings_requires_reasoning_parser_for_vllm_thinking_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            def write_settings(extra_args: list[str] | None = None) -> None:
                model = {
                    "backend": "vllm_serve",
                    "vllm_model": "/models/gemma4",
                    "thinking_token_budget_max": 512,
                }
                if extra_args is not None:
                    model["vllm_serve_extra_args"] = extra_args
                path.write_text(
                    json.dumps({"engine": {"models": {"gemma4-vllm": model}}}),
                    encoding="utf-8",
                )

            write_settings()

            with self.assertRaisesRegex(ValueError, "reasoning-parser"):
                load_settings(path)

            for extra_args in (
                ["--reasoning-parser", "gemma4"],
                ["--reasoning-parser=gemma4"],
            ):
                with self.subTest(extra_args=extra_args):
                    write_settings(extra_args)
                    settings = load_settings(path)
                    self.assertEqual(
                        settings.engine.models["gemma4-vllm"].vllm_serve_extra_args,
                        tuple(extra_args),
                    )

            write_settings(["--reasoning-parser", "--max-num-seqs", "8"])
            with self.assertRaisesRegex(ValueError, "reasoning-parser"):
                load_settings(path)

    def test_load_settings_validates_vllm_reasoning_efforts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"

            def write_settings(reasoning_efforts: list[str]) -> None:
                path.write_text(
                    json.dumps(
                        {
                            "engine": {
                                "models": {
                                    "gemma4-vllm": {
                                        "backend": "vllm_serve",
                                        "vllm_model": "/models/gemma4",
                                        "reasoning_efforts": reasoning_efforts,
                                    }
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            supported_efforts = [
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
            ]
            write_settings(supported_efforts)
            settings = load_settings(path)
            self.assertEqual(
                settings.engine.models["gemma4-vllm"].reasoning_efforts,
                tuple(supported_efforts),
            )

            write_settings(["off", "thorough"])
            with self.assertRaisesRegex(ValueError, "vllm_serve reasoning_efforts"):
                load_settings(path)

    def test_load_settings_rejects_excessive_thinking_token_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            missing_local_path = Path(tmpdir) / "missing-local.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test",\n'
                    '        "thinking_token_budget_max": 4097\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous_local_env = os.environ.get("LLM_POOL_LOCAL_SETTINGS_PATH")
            os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = str(missing_local_path)
            try:
                with self.assertRaisesRegex(ValueError, "thinking_token_budget_max"):
                    load_settings(path)
            finally:
                if previous_local_env is None:
                    os.environ.pop("LLM_POOL_LOCAL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = previous_local_env

    def test_load_settings_reads_engine_model_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "service": {"host": "0.0.0.0", "port": 9999, "log_level": "debug"},\n'
                    '  "engine": {\n'
                    '    "backend": "llama_server",\n'
                    '    "decoding": {\n'
                    '      "top_k": 3,\n'
                    '      "top_p": 0.7,\n'
                    '      "temperature": 0.2,\n'
                    '      "repetition_penalty": 1.1,\n'
                    '      "max_tokens": 300,\n'
                    '      "stop": ["</stop>"]\n'
                    "    },\n"
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test",\n'
                    '        "device": "cpu",\n'
                    '        "prompt_format": "qwen3_template",\n'
                    '        "enable_thinking": false,\n'
                    '        "target_inflight": 3,\n'
                    '        "enabled": false\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings.service.host, "0.0.0.0")
        self.assertEqual(settings.service.port, 9999)
        self.assertEqual(settings.engine.backend, "llama_server")
        self.assertEqual(settings.engine.models["test-model"].model_path, "/models/test")
        self.assertEqual(settings.engine.models["test-model"].device, "cpu")
        self.assertEqual(settings.engine.models["test-model"].prompt_format, "qwen3_template")
        self.assertFalse(settings.engine.models["test-model"].enable_thinking)
        self.assertEqual(settings.engine.models["test-model"].replicas, 1)
        self.assertEqual(settings.engine.models["test-model"].replica_max, 1)
        self.assertEqual(settings.engine.models["test-model"].target_inflight, 3)
        self.assertFalse(settings.engine.models["test-model"].enabled)
        self.assertEqual(settings.engine.decoding.top_k, 3)
        self.assertEqual(settings.engine.decoding.top_p, 0.7)
        self.assertEqual(settings.engine.decoding.temperature, 0.2)
        self.assertEqual(settings.engine.decoding.repetition_penalty, 1.1)
        self.assertEqual(settings.engine.decoding.max_tokens, 300)
        self.assertEqual(settings.engine.decoding.stop, ["</stop>"])
        self.assertEqual(settings.engine.fairness.default_weight, 1.0)
        self.assertEqual(settings.engine.fairness.weights, {})
        self.assertEqual(settings.engine.fairness.soft_max_inflight_per_key, 1)
        self.assertEqual(settings.engine.fairness.max_pending_per_key, 32)
        self.assertEqual(settings.engine.fairness.max_pending_per_executor, 128)
        self.assertEqual(settings.engine.fairness.idle_state_ttl_s, 300.0)

    def test_load_settings_applies_local_json_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            local_path = Path(tmpdir) / "local.json"
            settings_path.write_text(
                (
                    "{\n"
                    '  "service": {"host": "127.0.0.1", "port": 8011, "log_level": "info"},\n'
                    '  "engine": {\n'
                    '    "backend": "llama_server",\n'
                    '    "decoding": {\n'
                    '      "top_k": 1,\n'
                    '      "top_p": 1.0,\n'
                    '      "temperature": 0.1,\n'
                    '      "repetition_penalty": 1.0,\n'
                    '      "max_tokens": 256,\n'
                    '      "stop": ["<|im_end|>"]\n'
                    "    },\n"
                    '    "models": {\n'
                    '      "eurollm-9b": {\n'
                    '        "model_path": "/models/eurollm",\n'
                    '        "device": "cuda",\n'
                    '        "prompt_format": "generic",\n'
                    '        "enabled": true\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            local_path.write_text(
                (
                    "{\n"
                    '  "service": {"port": 18011},\n'
                    '  "engine": {\n'
                    '    "decoding": {\n'
                    '      "top_k": 7,\n'
                    '      "temperature": 0.4,\n'
                    '      "stop": ["</custom>"]\n'
                    "    },\n"
                    '    "models": {\n'
                    '      "new-model": {\n'
                    '        "model_path": "/models/new",\n'
                    '        "device": "cuda",\n'
                    '        "prompt_format": "qwen3_template",\n'
                    '        "enable_thinking": false,\n'
                    '        "enabled": false\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            previous_local_env = os.environ.get("LLM_POOL_LOCAL_SETTINGS_PATH")
            os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = str(local_path)
            try:
                settings = load_settings(settings_path)
            finally:
                if previous_local_env is None:
                    os.environ.pop("LLM_POOL_LOCAL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_LOCAL_SETTINGS_PATH"] = previous_local_env

        self.assertEqual(settings.service.host, "127.0.0.1")
        self.assertEqual(settings.service.port, 18011)
        self.assertIn("eurollm-9b", settings.engine.models)
        self.assertIn("new-model", settings.engine.models)
        self.assertEqual(settings.engine.models["new-model"].prompt_format, "qwen3_template")
        self.assertFalse(settings.engine.models["new-model"].enable_thinking)
        self.assertTrue(settings.engine.models["eurollm-9b"].enabled)
        self.assertFalse(settings.engine.models["new-model"].enabled)
        self.assertEqual(settings.engine.decoding.top_k, 7)
        self.assertEqual(settings.engine.decoding.top_p, 1.0)
        self.assertEqual(settings.engine.decoding.temperature, 0.4)
        self.assertEqual(settings.engine.decoding.stop, ["</custom>"])

    def test_load_settings_defaults_stop_list_to_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "llama_server",\n'
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test"\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings.engine.decoding.stop, [])

    def test_load_settings_reads_fairness_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "fairness": {\n'
                    '      "default_weight": 2.0,\n'
                    '      "weights": {" image ": 3.0, "pdf": 0.5},\n'
                    '      "soft_max_inflight_per_key": 2,\n'
                    '      "max_pending_per_key": 12,\n'
                    '      "max_pending_per_executor": 40,\n'
                    '      "idle_state_ttl_s": 90\n'
                    "    },\n"
                    '    "models": {}\n'
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings.engine.fairness.default_weight, 2.0)
        self.assertEqual(settings.engine.fairness.weights, {"image": 3.0, "pdf": 0.5})
        self.assertEqual(settings.engine.fairness.soft_max_inflight_per_key, 2)
        self.assertEqual(settings.engine.fairness.max_pending_per_key, 12)
        self.assertEqual(settings.engine.fairness.max_pending_per_executor, 40)
        self.assertEqual(settings.engine.fairness.idle_state_ttl_s, 90.0)

    def test_load_settings_rejects_invalid_fairness_configuration(self) -> None:
        invalid_fairness_values = (
            '{"default_weight": 0}',
            '{"weights": {"pdf": "nan"}}',
            '{"soft_max_inflight_per_key": 0}',
            '{"max_pending_per_key": 1.5}',
            '{"max_pending_per_executor": -1}',
            '{"idle_state_ttl_s": "inf"}',
        )
        for fairness_json in invalid_fairness_values:
            with self.subTest(fairness_json=fairness_json):
                with tempfile.TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / "settings.json"
                    path.write_text(
                        (
                            "{\n"
                            '  "engine": {\n'
                            f'    "fairness": {fairness_json},\n'
                            '    "models": {}\n'
                            "  }\n"
                            "}\n"
                        ),
                        encoding="utf-8",
                    )

                    with self.assertRaises(ValueError):
                        load_settings(path)

    def test_load_settings_reads_model_backend_specific_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "llama_server",\n'
                    '    "models": {\n'
                    '      "mixtral-exl3": {\n'
                    '        "model_path": "/models/mixtral-exl3",\n'
                    '        "backend": "exllamav3",\n'
                    '        "exllama_cache_size": 16384,\n'
                    '        "exllama_cache_quant": "8,4",\n'
                    '        "exllama_gpu_split": "24,24",\n'
                    '        "exllama_tensor_parallel": true,\n'
                    '        "exllama_tp_backend": "native",\n'
                    '        "exllama_max_batch_size": 32,\n'
                    '        "exllama_max_chunk_size": 1024,\n'
                    '        "exllama_max_q_size": 6,\n'
                    '        "exllama_max_rq_tokens": 2048\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["mixtral-exl3"]
        self.assertEqual(model.backend, "exllamav3")
        self.assertEqual(model.exllama_cache_size, 16384)
        self.assertEqual(model.exllama_cache_quant, "8,4")
        self.assertEqual(model.exllama_gpu_split, "24,24")
        self.assertTrue(model.exllama_tensor_parallel)
        self.assertEqual(model.exllama_tp_backend, "native")
        self.assertEqual(model.exllama_max_batch_size, 32)
        self.assertEqual(model.exllama_max_chunk_size, 1024)
        self.assertEqual(model.exllama_max_q_size, 6)
        self.assertEqual(model.exllama_max_rq_tokens, 2048)

    def test_load_settings_reads_llama_cpp_backend_specific_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "llama_cpp",\n'
                    '    "models": {\n'
                    '      "test-gguf": {\n'
                    '        "model_path": "/models/test.gguf",\n'
                    '        "backend": "llama_cpp",\n'
                    '        "gguf_n_gpu_layers": 42,\n'
                    '        "gguf_n_ctx": 8192,\n'
                    '        "gguf_flash_attn": "off",\n'
                    '        "gguf_type_k": "q8_0",\n'
                    '        "gguf_type_v": "q4_0"\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["test-gguf"]
        self.assertEqual(model.backend, "llama_cpp")
        self.assertEqual(model.gguf_n_gpu_layers, 42)
        self.assertEqual(model.gguf_n_ctx, 8192)
        self.assertEqual(model.gguf_flash_attn, "off")
        self.assertEqual(model.gguf_type_k, "q8_0")
        self.assertEqual(model.gguf_type_v, "q4_0")

    def test_load_settings_reads_openai_remote_model_without_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "frontier-large": {\n'
                    '        "backend": "openai_remote",\n'
                    '        "remote_api_kind": "chat_completions",\n'
                    '        "remote_base_url": "https://api.example.com/v1",\n'
                    '        "remote_api_key_env": "EXAMPLE_API_KEY",\n'
                    '        "remote_model": "provider-large-model",\n'
                    '        "remote_timeout_s": 45.5,\n'
                    '        "remote_health_check": "config_only",\n'
                    '        "remote_thinking": "DISABLED",\n'
                    '        "remote_prompt_cache_key_enabled": true,\n'
                    '        "remote_file_mode": "FILES_EXTRACT",\n'
                    '        "remote_file_purpose": "file-extract",\n'
                    '        "target_inflight": 3,\n'
                    '        "enabled": false\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["frontier-large"]
        self.assertIsNone(model.model_path)
        self.assertEqual(model.backend, "openai_remote")
        self.assertEqual(model.remote_api_kind, "chat_completions")
        self.assertEqual(model.remote_base_url, "https://api.example.com/v1")
        self.assertEqual(model.remote_api_key_env, "EXAMPLE_API_KEY")
        self.assertEqual(model.remote_model, "provider-large-model")
        self.assertEqual(model.remote_timeout_s, 45.5)
        self.assertEqual(model.remote_health_check, "config_only")
        self.assertEqual(model.remote_max_retries, 0)
        self.assertEqual(model.remote_thinking, "disabled")
        self.assertTrue(model.remote_prompt_cache_key_enabled)
        self.assertEqual(model.remote_file_mode, "files_extract")
        self.assertEqual(model.remote_file_purpose, "file-extract")
        self.assertEqual(model.target_inflight, 3)
        self.assertFalse(model.enabled)

    def test_load_settings_reads_anthropic_remote_model_without_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "claude-sonnet-5.5": {\n'
                    '        "backend": "anthropic_remote",\n'
                    '        "remote_api_kind": "messages",\n'
                    '        "remote_base_url": "https://api.anthropic.com/v1",\n'
                    '        "remote_api_key_env": "ANTHROPIC_API_KEY",\n'
                    '        "remote_model": "claude-sonnet-5-5",\n'
                    '        "remote_timeout_s": 600,\n'
                    '        "remote_health_check": "config_only",\n'
                    '        "remote_thinking": "DISABLED",\n'
                    '        "target_inflight": 2,\n'
                    '        "modalities": ["text"],\n'
                    '        "enabled": false\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["claude-sonnet-5.5"]
        self.assertIsNone(model.model_path)
        self.assertEqual(model.backend, "anthropic_remote")
        self.assertEqual(model.remote_api_kind, "messages")
        self.assertEqual(model.remote_base_url, "https://api.anthropic.com/v1")
        self.assertEqual(model.remote_api_key_env, "ANTHROPIC_API_KEY")
        self.assertEqual(model.remote_model, "claude-sonnet-5-5")
        self.assertEqual(model.remote_timeout_s, 600.0)
        self.assertEqual(model.remote_health_check, "config_only")
        self.assertEqual(model.remote_max_retries, 0)
        self.assertEqual(model.remote_thinking, "disabled")
        self.assertEqual(model.target_inflight, 2)
        self.assertEqual(model.modalities, ("text",))
        self.assertFalse(model.enabled)

    def test_load_settings_reads_llama_server_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "gemma4-gguf": {\n'
                    '        "model_path": "/models/gemma.gguf",\n'
                    '        "backend": "llama_server",\n'
                    '        "llama_server_binary": "/opt/llama-server",\n'
                    '        "llama_server_host": "127.0.0.1",\n'
                    '        "llama_server_port": 18089,\n'
                    '        "llama_server_model_alias": "gemma-local",\n'
                    '        "llama_server_timeout_s": 33.5,\n'
                    '        "llama_server_start_timeout_s": 44.5,\n'
                    '        "llama_server_stop_timeout_s": 3.5,\n'
                    '        "llama_server_library_path": ["/cuda/lib", "/extra/lib"],\n'
                    '        "llama_server_api_key": "local-secret",\n'
                    '        "llama_server_n_ctx": 4096,\n'
                    '        "llama_server_n_gpu_layers": "999",\n'
                    '        "llama_server_flash_attn": "ON",\n'
                    '        "llama_server_mmproj_path": "/models/mmproj.gguf",\n'
                    '        "llama_server_image_max_tokens": 512,\n'
                    '        "llama_server_draft_model_path": "/models/mtp.gguf",\n'
                    '        "llama_server_spec_type": "draft-mtp",\n'
                    '        "llama_server_spec_draft_n_max": 4,\n'
                    '        "llama_server_spec_draft_p_min": 0.25,\n'
                    '        "llama_server_spec_draft_ngl": "999",\n'
                    '        "llama_server_reasoning": "off",\n'
                    '        "llama_server_extra_args": ["--jinja"]\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["gemma4-gguf"]
        self.assertEqual(model.backend, "llama_server")
        self.assertEqual(model.llama_server_binary, "/opt/llama-server")
        self.assertEqual(model.llama_server_port, 18089)
        self.assertEqual(model.llama_server_model_alias, "gemma-local")
        self.assertEqual(model.llama_server_timeout_s, 33.5)
        self.assertEqual(model.llama_server_start_timeout_s, 44.5)
        self.assertEqual(model.llama_server_stop_timeout_s, 3.5)
        self.assertEqual(model.llama_server_library_path, ("/cuda/lib", "/extra/lib"))
        self.assertEqual(model.llama_server_api_key, "local-secret")
        self.assertEqual(model.llama_server_n_ctx, 4096)
        self.assertEqual(model.llama_server_n_gpu_layers, "999")
        self.assertEqual(model.llama_server_flash_attn, "on")
        self.assertEqual(model.llama_server_mmproj_path, "/models/mmproj.gguf")
        self.assertEqual(model.llama_server_image_max_tokens, 512)
        self.assertEqual(model.llama_server_draft_model_path, "/models/mtp.gguf")
        self.assertEqual(model.llama_server_spec_type, "draft-mtp")
        self.assertEqual(model.llama_server_spec_draft_n_max, 4)
        self.assertEqual(model.llama_server_spec_draft_p_min, 0.25)
        self.assertEqual(model.llama_server_spec_draft_ngl, "999")
        self.assertEqual(model.llama_server_reasoning, "off")
        self.assertEqual(model.llama_server_extra_args, ("--jinja",))

    def test_load_settings_reads_vllm_serve_model_without_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "gemma4-vllm": {\n'
                    '        "backend": "vllm_serve",\n'
                    '        "vllm_model": "/models/nvidia/Gemma-4-26B-A4B-NVFP4",\n'
                    '        "vllm_dtype": "auto",\n'
                    '        "vllm_gpu_memory_utilization": 0.55,\n'
                    '        "vllm_kv_cache_memory_bytes": 2147483648,\n'
                    '        "vllm_kv_cache_dtype": "fp8",\n'
                    '        "vllm_max_model_len": 8192,\n'
                    '        "vllm_tensor_parallel_size": 2,\n'
                    '        "vllm_trust_remote_code": true,\n'
                    '        "vllm_enforce_eager": true,\n'
                    '        "vllm_limit_mm_per_prompt": {"image": 1},\n'
                    '        "vllm_mm_processor_kwargs": {"max_soft_tokens": 560},\n'
                    '        "vllm_speculative_method": "mtp",\n'
                    '        "vllm_speculative_model": "google/gemma-4-26B-A4B-it-assistant",\n'
                    '        "vllm_speculative_moe_backend": "triton",\n'
                    '        "vllm_speculative_attention_backend": "triton_attn",\n'
                    '        "vllm_num_speculative_tokens": 4,\n'
                    '        "vllm_serve_binary": "/opt/vllm/bin/vllm",\n'
                    '        "vllm_serve_host": "127.0.0.1",\n'
                    '        "vllm_serve_port": 18090,\n'
                    '        "vllm_serve_model_alias": "gemma-local",\n'
                    '        "vllm_serve_timeout_s": 33.5,\n'
                    '        "vllm_serve_start_timeout_s": 44.5,\n'
                    '        "vllm_serve_stop_timeout_s": 3.5,\n'
                    '        "vllm_serve_library_path": ["/cuda/lib", "/extra/lib"],\n'
                    '        "vllm_serve_env": {"VLLM_USE_FLASHINFER_SAMPLER": "0"},\n'
                    '        "vllm_serve_api_key": "local-secret",\n'
                    '        "vllm_serve_extra_args": ["--tool-call-parser", "gemma4"]\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["gemma4-vllm"]
        self.assertIsNone(model.model_path)
        self.assertEqual(model.backend, "vllm_serve")
        self.assertEqual(model.vllm_model, "/models/nvidia/Gemma-4-26B-A4B-NVFP4")
        self.assertEqual(model.vllm_dtype, "auto")
        self.assertEqual(model.vllm_gpu_memory_utilization, 0.55)
        self.assertEqual(model.vllm_kv_cache_memory_bytes, 2147483648)
        self.assertEqual(model.vllm_kv_cache_dtype, "fp8")
        self.assertEqual(model.vllm_max_model_len, 8192)
        self.assertEqual(model.vllm_tensor_parallel_size, 2)
        self.assertTrue(model.vllm_trust_remote_code)
        self.assertTrue(model.vllm_enforce_eager)
        self.assertEqual(model.vllm_limit_mm_per_prompt, (("image", 1),))
        self.assertEqual(model.vllm_mm_processor_kwargs, (("max_soft_tokens", 560),))
        self.assertEqual(model.vllm_speculative_method, "mtp")
        self.assertEqual(model.vllm_speculative_model, "google/gemma-4-26B-A4B-it-assistant")
        self.assertEqual(model.vllm_speculative_moe_backend, "triton")
        self.assertEqual(model.vllm_speculative_attention_backend, "triton_attn")
        self.assertEqual(model.vllm_num_speculative_tokens, 4)
        self.assertEqual(model.vllm_serve_binary, "/opt/vllm/bin/vllm")
        self.assertEqual(model.vllm_serve_port, 18090)
        self.assertEqual(model.vllm_serve_model_alias, "gemma-local")
        self.assertEqual(model.vllm_serve_timeout_s, 33.5)
        self.assertEqual(model.vllm_serve_start_timeout_s, 44.5)
        self.assertEqual(model.vllm_serve_stop_timeout_s, 3.5)
        self.assertEqual(model.vllm_serve_library_path, ("/cuda/lib", "/extra/lib"))
        self.assertEqual(model.vllm_serve_env, (("VLLM_USE_FLASHINFER_SAMPLER", "0"),))
        self.assertEqual(model.vllm_serve_api_key, "local-secret")
        self.assertEqual(model.vllm_serve_extra_args, ("--tool-call-parser", "gemma4"))

    def test_load_settings_reads_trtllm_serve_model_without_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "gemma4-trtllm": {\n'
                    '        "backend": "trtllm_serve",\n'
                    '        "target_inflight": 4,\n'
                    '        "trtllm_model": "/models/nvidia/Gemma-4-26B-A4B-NVFP4",\n'
                    '        "trtllm_trust_remote_code": true,\n'
                    '        "trtllm_max_seq_len": 20480,\n'
                    '        "trtllm_kv_cache_memory_bytes": 8589934592,\n'
                    '        "trtllm_max_num_tokens": 8192,\n'
                    '        "trtllm_enable_chunked_prefill": false,\n'
                    '        "trtllm_kv_cache_dtype": "fp8",\n'
                    '        "trtllm_serve_binary": "/opt/trtllm/bin/trtllm-serve",\n'
                    '        "trtllm_serve_host": "127.0.0.1",\n'
                    '        "trtllm_serve_port": 18091,\n'
                    '        "trtllm_serve_model_alias": "gemma-local",\n'
                    '        "trtllm_serve_timeout_s": 33.5,\n'
                    '        "trtllm_serve_start_timeout_s": 644.5,\n'
                    '        "trtllm_serve_stop_timeout_s": 33.5,\n'
                    '        "trtllm_serve_library_path": ["/opt/openmpi/lib", "/cuda/lib"],\n'
                    '        "trtllm_serve_env": {"CUDA_HOME": "/cuda"},\n'
                    '        "trtllm_serve_config_path": "/models/gemma4-trtllm.yaml",\n'
                    '        "trtllm_serve_reasoning_parser": "gemma4",\n'
                    '        "trtllm_serve_tool_parser": "gemma4"\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        model = settings.engine.models["gemma4-trtllm"]
        self.assertIsNone(model.model_path)
        self.assertEqual(model.backend, "trtllm_serve")
        self.assertEqual(
            model.trtllm_model,
            "/models/nvidia/Gemma-4-26B-A4B-NVFP4",
        )
        self.assertTrue(model.trtllm_trust_remote_code)
        self.assertEqual(model.target_inflight, 4)
        self.assertEqual(model.trtllm_max_seq_len, 20480)
        self.assertEqual(model.trtllm_kv_cache_memory_bytes, 8589934592)
        self.assertEqual(model.trtllm_max_num_tokens, 8192)
        self.assertFalse(model.trtllm_enable_chunked_prefill)
        self.assertEqual(model.trtllm_kv_cache_dtype, "fp8")
        self.assertEqual(
            model.trtllm_serve_binary,
            "/opt/trtllm/bin/trtllm-serve",
        )
        self.assertEqual(model.trtllm_serve_port, 18091)
        self.assertEqual(model.trtllm_serve_model_alias, "gemma-local")
        self.assertEqual(model.trtllm_serve_timeout_s, 33.5)
        self.assertEqual(model.trtllm_serve_start_timeout_s, 644.5)
        self.assertEqual(model.trtllm_serve_stop_timeout_s, 33.5)
        self.assertEqual(
            model.trtllm_serve_library_path,
            ("/opt/openmpi/lib", "/cuda/lib"),
        )
        self.assertEqual(model.trtllm_serve_env, (("CUDA_HOME", "/cuda"),))
        self.assertEqual(
            model.trtllm_serve_config_path,
            "/models/gemma4-trtllm.yaml",
        )
        self.assertEqual(model.trtllm_serve_reasoning_parser, "gemma4")
        self.assertEqual(model.trtllm_serve_tool_parser, "gemma4")

    def test_load_settings_defaults_target_inflight_to_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test"\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings.engine.models["test-model"].replicas, 1)
        self.assertEqual(settings.engine.models["test-model"].replica_max, 1)
        self.assertEqual(settings.engine.models["test-model"].target_inflight, 1)

    def test_load_settings_reads_replica_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test",\n'
                    '        "replicas": 3,\n'
                    '        "replica_max": 4\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings.engine.models["test-model"].replicas, 3)
        self.assertEqual(settings.engine.models["test-model"].replica_max, 4)

    def test_load_settings_rejects_replicas_above_replica_max(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "test-model": {\n'
                    '        "model_path": "/models/test",\n'
                    '        "replicas": 3,\n'
                    '        "replica_max": 2\n'
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as exc_info:
                load_settings(path)

        self.assertEqual(
            str(exc_info.exception),
            "model 'test-model' has replicas=3 greater than replica_max=2",
        )
