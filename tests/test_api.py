from __future__ import annotations

import asyncio
import importlib
import importlib.util
from io import BytesIO
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None

if HAS_FASTAPI:
    from fastapi.testclient import TestClient
    from starlette.requests import ClientDisconnect


@unittest.skipUnless(HAS_FASTAPI, "fastapi not installed")
class ApiTests(unittest.TestCase):
    def _create_client(self, settings_text: str | None = None) -> TestClient:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                settings_text
                or (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "test-model": {"model_path": "/tmp/test-model", "enabled": true},\n'
                    '      "disabled-model": {"model_path": "/tmp/disabled-model", "enabled": false}\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous = os.environ.get("LLM_POOL_SETTINGS_PATH")
            os.environ["LLM_POOL_SETTINGS_PATH"] = str(settings_path)
            try:
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                app = main.create_app(settings_path)
            finally:
                if previous is None:
                    os.environ.pop("LLM_POOL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_SETTINGS_PATH"] = previous
        return TestClient(app)

    def test_rendered_prompt_requires_both_opt_ins_and_stays_in_completion_metadata(self) -> None:
        from app.engine.vllm_serve import VllmServeEngine

        base = {"backend": "vllm_serve", "vllm_model": "/tmp/test-model", "prompt_format": "gemma4_template",
                "vllm_serve_extra_args": ["--enable-auto-tool-choice", "--tool-call-parser", "gemma4"]}
        verified = {**base, "vllm_serve_return_prompt_text": True}
        models = {"local": verified, "other": base, "external": {**verified, "vllm_serve_host": "192.0.2.1"}}
        prompt = "  <|turn>user\nCafé ☃\n<turn|>\n"
        tool = {"type": "function", "function": {"name": "lookup", "description": "Read a number.",
                                                "parameters": {"type": "object"}}}

        def runtime(name, config):
            return mock.Mock(remote_model=name, config=config, context_window=8192)

        def stream(*args):
            chunks = [
                {"prompt_text": prompt, "choices": [{"delta": {"role": "assistant"}}]},
                {"prompt_text": None, "choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]},
            ]
            return BytesIO(("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode())

        with (
            mock.patch.object(VllmServeEngine, "_build_runtime", side_effect=runtime),
            mock.patch.object(VllmServeEngine, "_open_stream", side_effect=stream) as upstream,
            self._create_client(json.dumps({"engine": {"models": models}})) as client,
            self.assertLogs("uvicorn.error.llm_pool.metrics", level="INFO") as logs,
        ):
            catalog = client.get("/v1/admin/models").json()["models"]
            self.assertEqual({m["name"]: m["definition"]["vllm_serve_return_prompt_text"] for m in catalog},
                             {"local": True, "other": False, "external": True})
            for name in models:
                for tools in ([], [tool]):
                    request = {"model": name, "stream": True, "input": "Hello", "instructions": "System",
                               "tools": tools, "decoding": {"temperature": 0.3}}
                    for options in ({}, {"return_prompt_text": False}, {"return_prompt_text": True}):
                        enabled = name == "local" and options.get("return_prompt_text") is True
                        response = client.post("/v1/responses", json={**request, **options})
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertIn("event: response.completed", response.text)
                        self.assertEqual(response.text.count('"prompt_text"'), int(enabled))
                        terminal = json.loads(response.text.splitlines()[-2].removeprefix("data: "))
                        self.assertEqual(terminal["output_text"], "OK")
                        self.assertEqual(terminal["metadata"].get("prompt_text"), prompt if enabled else None)
                        payload = upstream.call_args.args[1]
                        if not options:
                            self.assertNotIn("return_prompt_text", payload)
                            original = payload
                        self.assertEqual(payload, {**original, "return_prompt_text": True} if enabled else original)
            self.assertEqual(client.post("/v1/responses", json={**request, "return_prompt_text": "true"}).status_code, 422)
            self.assertEqual(upstream.call_count, 18)
        self.assertNotIn("prompt_text", str(logs.output))
        self.assertNotIn("<|turn>", str(logs.output))

    def test_output_ceiling_is_advertised_and_enforced_before_dispatch(self) -> None:
        from app import engine as engine_module
        from app.schemas import EngineResult

        sent = []

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def complete(self, request):
                sent.append(request.decoding.max_tokens)
                return EngineResult(text="ok")

            def stream(self, request, emit, cancellation):
                return self.complete(request)

        profile = {"backend": "vllm_serve", "vllm_model": "/tmp/test-model"}
        models = {"standard": profile, "extended": {**profile, "max_output_tokens": 8192}}
        with (
            mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine),
            self._create_client(json.dumps({"engine": {"models": models}})) as client,
        ):
            catalog = client.get("/v1/admin/models").json()["models"]
            self.assertEqual({m["name"]: m["capabilities"]["max_output_tokens"] for m in catalog},
                             {"standard": 4096, "extended": 8192})
            for stream in (False, True):
                for name, tokens, status in (
                    ("standard", 4096, 200), ("standard", 4097, 400),
                    ("extended", 8192, 200), ("extended", 8193, 422),
                ):
                    response = client.post("/v1/responses", json={
                        "model": name, "input": "test", "stream": stream, "decoding": {"max_tokens": tokens},
                    })
                    self.assertEqual(response.status_code, status, response.text)
                    if status == 400:
                        self.assertEqual(response.json()["detail"]["code"], "max_tokens_out_of_range")
            response = client.post("/v1/responses", json={
                "model": "extended", "input": "test", "decoding": {"max_tokens": 8192}, "thinking_token_budget": 4097,
            })
            self.assertEqual(response.status_code, 422)
        self.assertEqual(sent, [4096, 8192, 4096, 8192])

    def test_tool_calls_survive_the_routed_stream_and_require_launch_flags(self) -> None:
        from app import engine as engine_module
        from app.schemas import EngineResult, ResponseMetrics, ToolCall

        call = ToolCall.model_validate({
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":"example"}'},
        })
        dispatched = []

        class FakeVllmServeEngine:
            def __init__(self, scoped_settings):
                self._models = {name: object() for name in scoped_settings.engine.models}

            def stream(self, request, emit, cancellation):
                dispatched.append(request)
                return EngineResult(
                    text="",
                    metrics=ResponseMetrics(engine_finish_reason="tool_calls"),
                    tool_calls=(call,),
                )

        models = {
            name: {
                "backend": "vllm_serve", "vllm_model": "/tmp/vllm-model",
                "vllm_serve_extra_args": flags,
            }
            for name, flags in {
                "tools": ["--enable-auto-tool-choice", "--tool-call-parser=gemma4"],
                "parser-only": ["--tool-call-parser", "gemma4"],
                "auto-only": ["--enable-auto-tool-choice"],
                "auto-disabled": [
                    "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
                    "--no-enable-auto-tool-choice",
                ],
                "alias-enabled": [
                    "--no-enable-auto-tool-choice", "--enable_auto_tool_choice",
                    "--tool_call_parser", "gemma4",
                ],
            }.items()
        }
        models["stub"] = {"backend": "stub", "model_path": "/tmp/test-model"}
        models["tools"]["tool_loop_reasoning"] = "except_when_closed"
        models["alias-enabled"]["tool_loop_reasoning"] = "never"
        models["parser-only"]["ordered_system_messages"] = False
        settings = json.dumps({"engine": {"backend": "stub", "models": models}})
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Current turn context"},
            {"role": "user", "content": "Look this up"},
        ]
        request = {
            "stream": True,
            "tools": [{
                "type": "function",
                "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object"}},
            }],
        }

        with mock.patch.object(engine_module, "VllmServeEngine", FakeVllmServeEngine):
            with self._create_client(settings) as client:
                catalog = client.get("/v1/admin/models").json()["models"]
                capabilities = {
                    model["name"]: model["capabilities"]["tool_calling"]
                    for model in catalog
                }
                ordered = {model["name"]: model["capabilities"]["ordered_system_messages"] for model in catalog}
                for item in catalog:
                    expected = models[item["name"]].get("tool_loop_reasoning", "always")
                    self.assertEqual(item["capabilities"]["tool_loop_reasoning"], expected)
                    self.assertEqual(item["definition"]["tool_loop_reasoning"], expected)
                self.assertTrue(ordered["tools"])
                self.assertFalse(ordered["parser-only"])
                response = client.post("/v1/responses", json={"model": "parser-only", "messages": messages})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(response.json()["detail"]["code"], "ordered_system_messages_unsupported")
                for model in ("parser-only", "auto-only", "auto-disabled", "stub"):
                    with self.subTest(model=model):
                        response = client.post("/v1/responses", json={
                            **request, "model": model, "input": "Look this up",
                        })
                        self.assertEqual(response.status_code, 400, response.text)
                        self.assertEqual(response.json()["detail"]["code"], "tools_unsupported")
                self.assertEqual(dispatched, [])

                for model in ("tools", "alias-enabled"):
                    with self.subTest(model=model):
                        response = client.post("/v1/responses", json={**request, "model": model, "messages": messages})
                        self.assertEqual(response.status_code, 200, response.text)
                        terminal = response.text.strip().split("\n\n")[-1].splitlines()
                        self.assertEqual(terminal[0], "event: response.completed")
                        payload = json.loads(terminal[1].removeprefix("data: "))
                        self.assertEqual(payload["finish_reason"], "tool_calls")
                        self.assertEqual(payload["tool_calls"], [call.model_dump()])

        self.assertEqual(capabilities, {
            "tools": True, "parser-only": False, "auto-only": False, "stub": False,
            "auto-disabled": False, "alias-enabled": True,
        })
        self.assertEqual(len(dispatched), 2)
        self.assertEqual(
            [message.model_dump(exclude_defaults=True) for message in dispatched[0].messages],
            messages,
        )

    def test_api_rejects_invalid_tool_messages_and_nonstreaming_tools(self) -> None:
        tool = {"function": {"name": "web_search", "description": "Search", "parameters": {}}}
        tool_call = {"id": "call_1", "function": {"name": "web_search", "arguments": "{}"}}
        cases = (
            {"input": "Hello", "stream": False, "tools": [tool]},
            {"messages": [{"role": "tool", "content": "result"}]},
            {"messages": [{"role": "user", "content": "Hello", "tool_call_id": "call_1"}]},
            {"messages": [{"role": "user", "content": "Hello", "tool_calls": [tool_call]}]},
        )
        with self._create_client() as client:
            for fields in cases:
                with self.subTest(fields=fields):
                    response = client.post("/v1/responses", json={"model": "test-model", "stream": True, **fields})
                    self.assertEqual(response.status_code, 422, response.text)

    def test_remote_tool_calls_and_results_round_trip_through_sse(self) -> None:
        from app.engine.openai_remote import OpenAIRemoteEngine

        profile = {
            "backend": "openai_remote", "remote_api_kind": "chat_completions", "remote_tool_calling": True,
            "remote_base_url": "https://example.test", "remote_api_key_env": "TOOL_TEST_KEY",
            "remote_model": "test-model", "remote_thinking": "enabled",
            "context_limit_tokens": 2048,
        }
        settings = json.dumps({"engine": {"models": {"chat": profile}}})
        tool = {"type": "function", "function": {"name": "fixture", "description": "Read a test value", "parameters": {}}}
        call = {"type": "function", "id": "call_1", "function": {"name": "fixture", "arguments": "{}"}}
        request = {"model": "chat", "stream": True, "tools": [tool], "allow_remote": True}
        user = {"role": "user", "content": "What is the test value?"}
        earlier_turn = [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Ready?"},
            {"role": "assistant", "content": "Yes.", "reasoning_content": "Acknowledge the user."},
        ]
        def stream(*choices):
            chunks = (json.dumps({"choices": [choice]}) for choice in choices)
            return BytesIO(("".join(f"data: {chunk}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode())

        with (
            mock.patch.dict(os.environ, {"TOOL_TEST_KEY": "fake"}),
            mock.patch.object(OpenAIRemoteEngine, "_open_stream", side_effect=[
                stream(
                    {"delta": {"reasoning_content": "Read the "}},
                    {"delta": {"reasoning_content": "test value."}},
                    {"delta": {"tool_calls": [{**call, "index": 0}]}, "finish_reason": "tool_calls"},
                ),
                stream({"delta": {"content": "Tulip"}, "finish_reason": "stop"}),
                BytesIO(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'),
            ]) as upstream,
            self._create_client(settings) as client,
        ):
            catalog, = client.get("/v1/admin/models").json()["models"]
            self.assertTrue(catalog["capabilities"]["tool_calling"])
            self.assertEqual(catalog["context_limit_tokens"], 2048)
            first = client.post("/v1/responses", json={**request, "messages": [*earlier_turn, user]})
            self.assertEqual(first.status_code, 200, first.text)
            terminal = json.loads(first.text.splitlines()[-2].removeprefix("data: "))
            self.assertEqual(terminal["reasoning_text"], "Read the test value.")
            self.assertEqual(first.text.count("event: response.reasoning_text.delta"), 2)
            self.assertNotIn("event: response.output_text.delta", first.text)
            self.assertTrue(upstream.call_args.args[1]["stream"])
            self.assertEqual(upstream.call_args.args[1]["stream_options"], {"include_usage": True})
            self.assertEqual(terminal["tool_calls"], [call])
            self.assertEqual(upstream.call_args.args[1]["tools"], [tool])
            self.assertEqual(upstream.call_args.args[1]["messages"], [
                earlier_turn[0], {**earlier_turn[1], "reasoning_content": ""},
                *earlier_turn[2:], user,
            ])

            assistant = {"role": "assistant", "content": "", "tool_calls": terminal["tool_calls"],
                         "reasoning_content": terminal["reasoning_text"]}
            result = {"role": "tool", "tool_call_id": "call_1", "content": "Tulip"}
            final_history = [*earlier_turn, user, assistant, result]
            final = client.post("/v1/responses", json={**request, "tools": [], "messages": final_history})
            self.assertEqual(final.status_code, 200, final.text)
            self.assertIn('"output_text": "Tulip"', final.text)
            self.assertEqual(upstream.call_args.args[1]["messages"], final_history)

            oversized_result = {**result, "content": "é" * 3200}
            rejected = client.post("/v1/responses", json={
                **request, "messages": [*earlier_turn, user, assistant, oversized_result],
            })
            self.assertEqual(rejected.status_code, 400, rejected.text)
            self.assertEqual(rejected.json()["detail"]["code"], "context_limit_exceeded")
            denied = client.post("/v1/responses", json={**request, "messages": [user], "allow_remote": False})
            self.assertEqual(denied.status_code, 403)
            self.assertEqual(denied.json()["detail"]["code"], "remote_execution_disallowed")
            self.assertEqual(upstream.call_count, 2)

            broken = client.post("/v1/responses", json={**request, "messages": [user]})
            self.assertEqual(broken.status_code, 200)
            self.assertIn("event: response.output_text.delta", broken.text)
            self.assertIn("event: response.failed", broken.text)
            self.assertIn("upstream_response_parse_failure", broken.text)
            self.assertNotIn("event: response.completed", broken.text)
            self.assertEqual(upstream.call_count, 3)

    def test_ordered_system_message_validation_and_admission(self) -> None:
        user = {"role": "user", "content": "Hello"}
        system = {"role": "system", "content": "Current turn context"}
        with self._create_client() as client:
            for stream in (False, True):
                with self.subTest(stream=stream):
                    response = client.post("/v1/responses", json={
                        "model": "test-model", "messages": [system, user], "stream": stream,
                    })
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertEqual(response.json()["detail"]["code"], "ordered_system_messages_unsupported")
            for messages in ([user, system], [{**system, "content": [{"type": "text", "text": "Hi"}]}, user]):
                response = client.post("/v1/responses", json={"model": "test-model", "messages": messages})
                self.assertEqual(response.status_code, 422, response.text)

    def test_ordered_system_message_cannot_split_tool_results(self) -> None:
        user = {"role": "user", "content": "Look this up"}
        system = {"role": "system", "content": "Current turn context"}
        assistant = {
            "role": "assistant", "content": "",
            "tool_calls": [
                {"id": call_id, "function": {"name": "lookup", "arguments": "{}"}}
                for call_id in ("call_1", "call_2")
            ],
        }
        first, second = (
            {"role": "tool", "content": "Result", "tool_call_id": call_id}
            for call_id in ("call_1", "call_2")
        )
        with self._create_client() as client:
            for messages in (
                [user, assistant, system, first, second],
                [user, assistant, first, system, system, second],
            ):
                with self.subTest(messages=messages):
                    response = client.post("/v1/responses", json={
                        "model": "test-model", "messages": messages, "stream": True,
                    })
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertIn("system messages cannot split a tool call from its results", response.text)

    def test_stream_batch_ms_requires_stream_and_stays_within_bounds(self) -> None:
        with self._create_client() as client:
            for stream, batch_ms in ((False, 1), (True, -1), (True, 101)):
                with self.subTest(stream=stream, batch_ms=batch_ms):
                    response = client.post("/v1/responses", json={
                        "model": "test-model", "input": "Hello", "stream": stream, "stream_batch_ms": batch_ms,
                    })
                    self.assertEqual(response.status_code, 422, response.text)

    def test_json_response_mode_returns_response_envelope(self) -> None:
        client = self._create_client()

        response = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello world",
                "instructions": "Translate to Dutch.",
                "stream": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["object"], "response")
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["output"][0]["type"], "output_text")
        self.assertIn("Hello world", payload["output_text"])
        self.assertIn("metrics", payload)
        self.assertIn("engine_queue_wait_ms", payload["metrics"])
        self.assertIn("backend_inference_wall_ms", payload["metrics"])
        self.assertIn("engine_total_wall_ms", payload["metrics"])
        self.assertIn("engine_outside_backend_wall_ms", payload["metrics"])
        self.assertIn("pool_total_wall_ms", payload["metrics"])
        self.assertIn("gpu_generate_total_ms", payload["metrics"])
        self.assertEqual(payload["metadata"], {})

    def test_provider_metadata_reaches_json_and_stream_responses(self) -> None:
        client = self._create_client()
        from app.engine.stub import StubEngine
        from app.schemas import EngineResult

        result = EngineResult(
            text="OK",
            reasoning_text="Check first.",
            metadata={"upstream_response": {"id": "provider-1", "model": "kimi-k2.6"}},
        )
        with mock.patch.object(StubEngine, "complete", return_value=result):
            response = client.post(
                "/v1/responses",
                json={"model": "test-model", "input": "Hello"},
            )
            streamed = client.post(
                "/v1/responses",
                json={"model": "test-model", "input": "Hello", "stream": True},
            )

        expected = result.metadata
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["metadata"], expected)
        self.assertEqual(response.json()["reasoning_text"], "Check first.")
        self.assertEqual(streamed.status_code, 200)
        self.assertIn('"metadata": {"upstream_response": {"id": "provider-1", "model": "kimi-k2.6"}}', streamed.text)
        self.assertIn('"reasoning_text": "Check first."', streamed.text)

    def test_inference_log_includes_normalized_fairness_key(self) -> None:
        main = importlib.import_module("app.main")
        request = main.ResponseRequest(
            model="test-model",
            input="Hello",
            fairness_key="translation-service:image",
        )

        with mock.patch.object(main.LOGGER, "info") as log_info:
            main._log_inference("resp_test", request, main.ResponseMetrics())

        log_payload = json.loads(log_info.call_args.args[1])
        self.assertEqual(log_payload["fairness_key"], "translation-service:image")

    def test_response_endpoint_maps_request_admission_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "remote-model": {"model_path": "/tmp/remote-model", "enabled": true}\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous = os.environ.get("LLM_POOL_SETTINGS_PATH")
            os.environ["LLM_POOL_SETTINGS_PATH"] = str(settings_path)
            try:
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")

                class FakeEngine:
                    def admin_models_payload(self) -> dict[str, object]:
                        return {"models": []}

                    def admin_gpu_memory_payload(self) -> dict[str, object]:
                        return {"gpus": [], "models": [], "error": None}

                    def load_model(self, model_name: str, load_request=None) -> dict[str, object]:
                        del model_name, load_request
                        raise AssertionError("load_model should not be called in this test")

                    def unload_model(self, model_name: str) -> dict[str, object]:
                        del model_name
                        raise AssertionError("unload_model should not be called in this test")

                    def complete(self, request):
                        del request
                        raise main.RequestAdmissionError(
                            code="remote_execution_disallowed",
                            status_code=403,
                            message="remote execution is not allowed for this request",
                        )

                with mock.patch.object(main, "build_engine", return_value=FakeEngine()):
                    app = main.create_app(settings_path)
            finally:
                if previous is None:
                    os.environ.pop("LLM_POOL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_SETTINGS_PATH"] = previous

        client = TestClient(app)
        response = client.post(
            "/v1/responses",
            json={"model": "remote-model", "input": "Hello", "stream": False},
        )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(
            response.json()["detail"],
            {
                "code": "remote_execution_disallowed",
                "model": "remote-model",
                "message": "remote execution is not allowed for this request",
            },
        )

    def test_beam_size_is_rejected_before_dispatch(self) -> None:
        from app.engine import ModelRouterEngine

        with (
            self._create_client() as client,
            mock.patch.object(ModelRouterEngine, "complete") as complete,
            mock.patch.object(ModelRouterEngine, "stream") as stream,
        ):
            for decoding in ({"beam_size": 1}, {"beam_size": None}, {"beam_size": 2, "top_k": 5}):
                for streaming in (False, True):
                    with self.subTest(decoding=decoding, streaming=streaming):
                        response = client.post("/v1/responses", json={
                            "model": "test-model", "input": "hello", "decoding": decoding, "stream": streaming,
                        })
                        self.assertEqual(response.status_code, 422)
                        self.assertIn("decoding.beam_size", response.json()["detail"][0]["msg"])
            complete.assert_not_called()
            stream.assert_not_called()

    def test_unrelated_unknown_decoding_fields_are_still_ignored(self) -> None:
        with self._create_client() as client:
            response = client.post("/v1/responses", json={
                "model": "test-model", "input": "hello", "decoding": {"top_k": 5, "other": 1},
            })
        self.assertEqual(response.status_code, 200, response.text)

    def test_streaming_mode_returns_sse_events(self) -> None:
        client = self._create_client()

        response = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello world",
                "stream": True,
                "decoding": {
                    "top_k": 5,
                    "top_p": 0.9,
                    "temperature": 0.3,
                    "repetition_penalty": 1.0,
                    "max_tokens": 128,
                    "stop": ["<|im_end|>"],
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/event-stream; charset=utf-8")
        self.assertIn("event: response.created", response.text)
        self.assertIn("event: response.output_text.delta", response.text)
        self.assertIn("event: response.metrics", response.text)
        self.assertIn("event: response.completed", response.text)

        events = [item for item in response.text.strip().split("\n\n") if item.strip()]
        metrics = events[-2].split("data: ", 1)[1]
        metrics_payload = json.loads(metrics)
        self.assertIn("metrics", metrics_payload)
        self.assertIn("engine_total_wall_ms", metrics_payload["metrics"])
        self.assertIn("pool_total_wall_ms", metrics_payload["metrics"])
        completed = events[-1].split("data: ", 1)[1]
        completed_payload = json.loads(completed)
        self.assertEqual(completed_payload["output_text"], "Hello world")

    def test_native_streaming_serializes_live_deltas_and_finish_reason(self) -> None:
        main = importlib.import_module("app.main")
        from app.engine.scheduler import EngineStreamEvent
        from app.schemas import EngineResult

        class FakeStream:
            def __init__(self) -> None:
                self.events = [
                    EngineStreamEvent("reasoning_text.delta", "Check."),
                    EngineStreamEvent("output_text.delta", "Hel"),
                    EngineStreamEvent("output_text.delta", "lo"),
                ]
                self.cancelled = False

            def poll(self):
                return self.events.pop(0) if self.events else None

            @property
            def done(self) -> bool:
                return not self.events

            def result(self):
                return EngineResult(
                    text="Hello",
                    reasoning_text="Check.",
                    metrics=main.ResponseMetrics(
                        engine_output_tokens=1,
                        engine_finish_reason="stop",
                    ),
                )

            def cancel(self) -> None:
                self.cancelled = True

        stream = FakeStream()

        async def collect() -> list[str]:
            return [
                event
                async for event in main._native_stream_response(
                    "resp_test",
                    main.ResponseRequest(model="test-model", input="Hello", stream=True, stream_batch_ms=0),
                    stream,
                )
            ]

        body = "".join(asyncio.run(collect()))

        self.assertIn("event: response.reasoning_text.delta", body)
        self.assertEqual(body.count("event: response.output_text.delta"), 2)
        self.assertIn('"delta": "Hel"', body)
        self.assertIn('"delta": "lo"', body)
        self.assertIn('"engine_output_tokens": 1', body)
        self.assertIn('"finish_reason": "stop"', body)
        self.assertIn("event: response.completed", body)
        self.assertFalse(stream.cancelled)

    def test_closing_native_response_cancels_stream(self) -> None:
        main = importlib.import_module("app.main")

        class WaitingStream:
            done = False

            def __init__(self) -> None:
                self.cancelled = False

            def poll(self):
                return None

            def cancel(self) -> None:
                self.cancelled = True

        stream = WaitingStream()

        async def open_and_close() -> str:
            response = main._native_stream_response(
                "resp_test",
                main.ResponseRequest(model="test-model", input="Hello", stream=True),
                stream,
            )
            created = await anext(response)
            await response.aclose()
            return created

        created = asyncio.run(open_and_close())

        self.assertIn("event: response.created", created)
        self.assertTrue(stream.cancelled)

    def test_native_stream_batches_deltas_and_flushes_while_engine_is_idle(self) -> None:
        main = importlib.import_module("app.main")
        from app.engine.scheduler import EngineStreamEvent
        from app.schemas import EngineResult

        async def check() -> None:
            fragments = [EngineStreamEvent("output_text.delta", text) for text in ("A", " b", "c")]
            stream = mock.Mock(done=False)
            stream.poll.side_effect = lambda: fragments.pop(0) if fragments else None
            stream.result.return_value = EngineResult(text="A bc!")
            response = main._native_stream_response(
                "id", main.ResponseRequest(model="stub", input="Hi", stream=True, stream_batch_ms=20), stream,
            )
            try:
                self.assertIn("response.created", await anext(response))
                self.assertIn('"delta": "A"', await anext(response))
                self.assertIn('"delta": " bc"', await asyncio.wait_for(anext(response), 1))
                fragments.append(EngineStreamEvent("output_text.delta", "!"))
                stream.done = True
                self.assertIn('"delta": "!"', await anext(response))
                self.assertIn("response.metrics", await anext(response))
                self.assertIn("response.completed", await anext(response))
                self.assertIsNone(await anext(response, None))
                stream.cancel.assert_not_called()
            finally:
                await response.aclose()

        asyncio.run(check())

    def test_native_batch_deadline_does_not_move_as_deltas_arrive(self) -> None:
        main = importlib.import_module("app.main")
        from app.engine.scheduler import EngineStreamEvent

        elapsed_ms = 0
        fragments = iter("Abcdefgh")
        stream = mock.Mock(done=False)
        clock = mock.Mock()
        clock.time.side_effect = lambda: elapsed_ms / 1000

        def poll():
            nonlocal elapsed_ms
            elapsed_ms += 5
            text = next(fragments, None)
            if text is None:
                stream.done = True
                return None
            return EngineStreamEvent("output_text.delta", text)

        stream.poll.side_effect = poll

        async def check() -> None:
            with mock.patch.object(main.asyncio, "get_running_loop", return_value=clock):
                response = main._native_stream_response(
                    "id", main.ResponseRequest(model="stub", input="Hi", stream=True, stream_batch_ms=20), stream,
                )
                try:
                    self.assertIn("response.created", await anext(response))
                    self.assertIn('"delta": "A"', await anext(response))
                    self.assertIn('"delta": "bcde"', await anext(response))
                    self.assertEqual(elapsed_ms, 30)
                    self.assertFalse(stream.done)
                finally:
                    await response.aclose()

        asyncio.run(check())

    def test_native_batch_preserves_event_order_and_tool_calls(self) -> None:
        main = importlib.import_module("app.main")
        from app.engine.scheduler import EngineStreamEvent
        from app.schemas import EngineResult, ToolCall

        fragments = iter(EngineStreamEvent(kind, delta) for kind, delta in (
            ("reasoning_text.delta", "R"),
            ("reasoning_text.delta", "1"),
            ("reasoning_text.delta", "2"),
            ("output_text.delta", "A"),
            ("output_text.delta", "b"),
            ("output_text.delta", "x" * 256),
            ("output_text.delta", "c"),
        ))
        call = ToolCall.model_validate({
            "id": "call_1", "function": {"name": "lookup", "arguments": "{}"},
        })
        stream = mock.Mock(done=True)
        stream.poll.side_effect = lambda: next(fragments, None)
        stream.result.return_value = EngineResult(
            text="Ab" + "x" * 256 + "c", reasoning_text="R12", tool_calls=(call,),
        )

        async def collect():
            return [
                event async for event in main._native_stream_response(
                    "id", main.ResponseRequest(model="stub", input="Hi", stream=True, stream_batch_ms=100), stream,
                )
            ]

        events = [event.splitlines() for event in asyncio.run(collect())]
        self.assertEqual([lines[0] for lines in events], [
            "event: response.created",
            *["event: response.reasoning_text.delta"] * 2,
            *["event: response.output_text.delta"] * 4,
            "event: response.metrics",
            "event: response.completed",
        ])
        payloads = [json.loads(lines[1].removeprefix("data: ")) for lines in events]
        self.assertEqual([payload["delta"] for payload in payloads[1:-2]], ["R", "12", "A", "b", "x" * 256, "c"])
        self.assertEqual(payloads[-1]["tool_calls"], [call.model_dump()])
        stream.cancel.assert_not_called()

    def test_native_batch_stops_on_disconnect_with_pending_text(self) -> None:
        main = importlib.import_module("app.main")
        from app.engine.scheduler import EngineStreamEvent

        raw_request = mock.Mock(scope={"asgi": {"spec_version": "2.4"}})
        raw_request.is_disconnected = mock.AsyncMock(side_effect=[False, False, True])
        stream = mock.Mock(done=False)
        stream.poll.side_effect = [EngineStreamEvent("output_text.delta", text) for text in ("A", "b")]

        async def collect():
            return [
                event async for event in main._native_stream_response(
                    "id", main.ResponseRequest(model="stub", input="Hi", stream=True, stream_batch_ms=100),
                    stream, raw_request,
                )
            ]

        events = asyncio.run(collect())
        self.assertEqual(len(events), 2)
        self.assertIn("event: response.created", events[0])
        self.assertIn('"delta": "A"', events[1])
        self.assertEqual(stream.poll.call_count, 2)
        stream.result.assert_not_called()
        stream.cancel.assert_called_once_with()

    def test_native_stream_serializes_post_admission_failures(self) -> None:
        main = importlib.import_module("app.main")

        class FailedStream:
            done = True

            def __init__(self, error) -> None:
                self.error = error
                self.cancelled = False

            def poll(self):
                return None

            def result(self):
                raise self.error

            def cancel(self) -> None:
                self.cancelled = True

        cases = (
            (
                main.BackendExecutionError(
                    code="vllm_serve_invalid_request",
                    status_code=502,
                    message="context length exceeded",
                ),
                "vllm_serve_invalid_request",
                "context length exceeded",
            ),
            (
                main.ModelStateError("test-model", "model_unloading"),
                "model_unloading",
                "model 'test-model' is unavailable: model_unloading",
            ),
        )
        for error, code, message in cases:
            with self.subTest(code=code):
                stream = FailedStream(error)

                async def collect() -> str:
                    return "".join(
                        [
                            event
                            async for event in main._native_stream_response(
                                "resp_test",
                                main.ResponseRequest(
                                    model="test-model",
                                    input="Hello",
                                    stream=True,
                                ),
                                stream,
                            )
                        ]
                    )

                body = asyncio.run(collect())

                self.assertIn("event: response.created", body)
                self.assertIn("event: response.failed", body)
                self.assertIn(f'"code": "{code}"', body)
                self.assertIn(f'"message": "{message}"', body)
                self.assertNotIn("event: response.completed", body)
                self.assertTrue(stream.cancelled)

    def test_asgi_send_failure_cancels_stream_before_generator_starts(self) -> None:
        main = importlib.import_module("app.main")

        class WaitingStream:
            def __init__(self) -> None:
                self.cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

        stream = WaitingStream()
        generator_started = False

        async def never_started():
            nonlocal generator_started
            generator_started = True
            yield "unreachable"

        async def run_response() -> None:
            response = main._CancellableStreamingResponse(
                never_started(),
                media_type="text/event-stream",
                cancel=stream.cancel,
            )

            async def receive():
                return {"type": "http.disconnect"}

            async def send(message) -> None:
                del message
                raise OSError("client disconnected")

            with self.assertRaises(ClientDisconnect):
                await response(
                    {"type": "http", "asgi": {"spec_version": "2.4"}},
                    receive,
                    send,
                )

        asyncio.run(run_response())

        self.assertFalse(generator_started)
        self.assertTrue(stream.cancelled)

    def test_native_stream_polls_for_client_disconnect(self) -> None:
        main = importlib.import_module("app.main")

        class WaitingStream:
            done = False

            def __init__(self) -> None:
                self.cancelled = False

            def poll(self):
                return None

            def cancel(self) -> None:
                self.cancelled = True

        class DisconnectedRequest:
            scope = {"asgi": {"spec_version": "2.4"}}

            async def is_disconnected(self) -> bool:
                return True

        stream = WaitingStream()

        async def collect() -> str:
            return "".join(
                [
                    event
                    async for event in main._native_stream_response(
                        "resp_test",
                        main.ResponseRequest(
                            model="test-model",
                            input="Hello",
                            stream=True,
                        ),
                        stream,
                        DisconnectedRequest(),
                    )
                ]
            )

        body = asyncio.run(collect())

        self.assertIn("event: response.created", body)
        self.assertNotIn("event: response.completed", body)
        self.assertTrue(stream.cancelled)

    def test_models_endpoint_returns_enabled_models(self) -> None:
        client = self._create_client()

        response = client.get("/v1/models")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload, {"models": ["test-model"]})

    def test_admin_models_endpoint_returns_config_and_runtime_state(self) -> None:
        client = self._create_client()

        response = client.get("/v1/admin/models")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["models"]), 2)

        enabled_model = payload["models"][0]
        self.assertEqual(enabled_model["name"], "test-model")
        self.assertEqual(enabled_model["resolved_backend"], "stub")
        self.assertTrue(enabled_model["configured_enabled"])
        self.assertEqual(enabled_model["runtime_state"], "loaded")
        self.assertTrue(enabled_model["is_loaded"])
        self.assertEqual(enabled_model["replicas"], 1)
        self.assertEqual(enabled_model["replica_max"], 1)
        self.assertEqual(enabled_model["loaded_replicas"], 1)
        self.assertEqual(enabled_model["inflight_requests"], 0)
        self.assertEqual(enabled_model["queue_depth"], 0)
        self.assertEqual(enabled_model["runtime_inflight"], 0)
        self.assertEqual(enabled_model["configured_target_inflight"], 1)
        self.assertEqual(enabled_model["effective_target_inflight"], 1)
        self.assertEqual(
            enabled_model["fairness"],
            {
                "rejected_per_key_limit": 0,
                "rejected_executor_limit": 0,
                "keys": [],
            },
        )
        self.assertIsNone(enabled_model["last_error"])
        self.assertIn("vram_estimate_mib", enabled_model)
        self.assertIn("vram_estimate_source", enabled_model)
        self.assertEqual(enabled_model["load_constraints"], {})
        self.assertEqual(enabled_model["load_recommendations"], {})
        self.assertEqual(enabled_model["definition"]["model_path"], "/tmp/test-model")
        self.assertTrue(enabled_model["definition"]["enabled"])
        self.assertNotIn("exllama_cache_size", enabled_model["definition"])
        self.assertNotIn("gguf_n_ctx", enabled_model["definition"])

        disabled_model = payload["models"][1]
        self.assertEqual(disabled_model["name"], "disabled-model")
        self.assertEqual(disabled_model["resolved_backend"], "stub")
        self.assertFalse(disabled_model["configured_enabled"])
        self.assertEqual(disabled_model["runtime_state"], "unloaded")
        self.assertFalse(disabled_model["is_loaded"])
        self.assertEqual(disabled_model["replicas"], 1)
        self.assertEqual(disabled_model["replica_max"], 1)
        self.assertEqual(disabled_model["loaded_replicas"], 0)
        self.assertEqual(disabled_model["inflight_requests"], 0)
        self.assertEqual(disabled_model["queue_depth"], 0)
        self.assertEqual(disabled_model["runtime_inflight"], 0)
        self.assertEqual(disabled_model["configured_target_inflight"], 1)
        self.assertEqual(disabled_model["effective_target_inflight"], 1)
        self.assertEqual(
            disabled_model["fairness"],
            {
                "rejected_per_key_limit": 0,
                "rejected_executor_limit": 0,
                "keys": [],
            },
        )
        self.assertIsNone(disabled_model["last_error"])
        self.assertIn("vram_estimate_mib", disabled_model)
        self.assertIn("vram_estimate_source", disabled_model)
        self.assertEqual(disabled_model["load_constraints"], {})
        self.assertEqual(disabled_model["load_recommendations"], {})
        self.assertEqual(disabled_model["definition"]["model_path"], "/tmp/disabled-model")
        self.assertFalse(disabled_model["definition"]["enabled"])
        self.assertNotIn("exllama_cache_size", disabled_model["definition"])
        self.assertNotIn("gguf_n_ctx", disabled_model["definition"])

    def test_admin_settings_reload_updates_unloaded_model_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "old-model": {"model_path": "/tmp/old", "enabled": False},
                                "changed-model": {"model_path": "/tmp/before", "enabled": False},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))

            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "changed-model": {"model_path": "/tmp/after", "enabled": False},
                                "new-model": {"model_path": "/tmp/new", "enabled": True},
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(),
                {
                    "added_models": ["new-model"],
                    "removed_models": ["old-model"],
                    "updated_models": ["changed-model"],
                    "unchanged_models": [],
                    "service_restart_required": False,
                },
            )
            models = {
                item["name"]: item
                for item in client.get("/v1/admin/models").json()["models"]
            }
            self.assertEqual(set(models), {"changed-model", "new-model"})
            self.assertEqual(models["changed-model"]["definition"]["model_path"], "/tmp/after")
            self.assertEqual(models["new-model"]["runtime_state"], "unloaded")

    def test_admin_settings_reload_updates_display_of_loaded_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            model = {"model_path": "/tmp/test-model", "enabled": True}
            config = {"engine": {"backend": "stub", "models": {"test-model": model}}}
            path.write_text(json.dumps(config), encoding="utf-8")
            with mock.patch.dict(os.environ, {"LLM_POOL_SETTINGS_PATH": str(path)}):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(path))
            initial, = client.get("/v1/admin/models").json()["models"]
            self.assertEqual(initial["runtime_state"], "loaded")
            self.assertIsNone(initial["display"])

            model["display"] = {"display_name": "Test Model", "short_description": "Example description"}
            path.write_text(json.dumps(config), encoding="utf-8")
            response = client.post("/v1/admin/settings/reload")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["updated_models"], ["test-model"])
            updated, = client.get("/v1/admin/models").json()["models"]
            self.assertEqual(updated, {**initial, "display": model["display"]})
            self.assertEqual(client.get("/v1/models").json(), {"models": ["test-model"]})

    def test_admin_settings_reload_updates_tool_loop_reasoning_without_restarting_model(self) -> None:
        from app.engine.vllm_serve import VllmServeEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "settings.json"
            model = {
                "backend": "vllm_serve", "vllm_model": "/tmp/test-model", "enabled": True,
                "vllm_serve_extra_args": ["--enable-auto-tool-choice", "--tool-call-parser", "gemma4"],
            }
            config = {"engine": {"models": {"test-model": model}}}
            path.write_text(json.dumps(config), encoding="utf-8")
            runtime = mock.Mock(context_window=8192)
            sys.modules.pop("app.main", None)
            with (
                mock.patch.dict(os.environ, LLM_POOL_SETTINGS_PATH=str(path)),
                mock.patch.object(VllmServeEngine, "_build_runtime", return_value=runtime) as build,
                TestClient(importlib.import_module("app.main").app) as client,
            ):
                for policy in ("never", "except_when_closed", "always"):
                    model["tool_loop_reasoning"] = policy
                    path.write_text(json.dumps(config), encoding="utf-8")
                    response = client.post("/v1/admin/settings/reload")
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["updated_models"], ["test-model"])
                    entry, = client.get("/v1/admin/models").json()["models"]
                    self.assertEqual(entry["runtime_state"], "loaded")
                    self.assertEqual(entry["capabilities"]["tool_loop_reasoning"], policy)
                    self.assertEqual(entry["definition"]["tool_loop_reasoning"], policy)
                build.assert_called_once()
                runtime.close.assert_not_called()

    def test_admin_settings_reload_rejects_loaded_model_definition_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "loaded-model": {"model_path": "/tmp/before", "enabled": True}
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "loaded-model": {"model_path": "/tmp/after", "enabled": True}
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["detail"]["code"], "settings_reload_conflict")
            self.assertEqual(
                response.json()["detail"]["conflicts"],
                ["engine.models.loaded-model"],
            )
            model = client.get("/v1/admin/models").json()["models"][0]
            self.assertEqual(model["definition"]["model_path"], "/tmp/before")

    def test_admin_settings_reload_rejects_invalid_json_without_changing_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "known-model": {"model_path": "/tmp/known", "enabled": False}
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))
            settings_path.write_text("{not-json", encoding="utf-8")

            response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"]["code"], "invalid_settings")
            models = client.get("/v1/admin/models").json()["models"]
            self.assertEqual([model["name"] for model in models], ["known-model"])

    def test_admin_settings_reload_validation_failure_is_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "keep-model": {
                                    "model_path": "/tmp/keep",
                                    "backend": "stub",
                                    "enabled": False,
                                },
                                "drop-model": {
                                    "model_path": "/tmp/drop",
                                    "backend": "stub",
                                    "enabled": False,
                                },
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))

            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "",
                            "models": {
                                "keep-model": {
                                    "model_path": "/tmp/keep",
                                    "backend": "stub",
                                    "enabled": False,
                                },
                                "added-model": {
                                    "model_path": "/tmp/added",
                                    "enabled": False,
                                },
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"]["code"], "invalid_settings")
            models = client.get("/v1/admin/models")
            self.assertEqual(models.status_code, 200)
            self.assertEqual(
                [model["name"] for model in models.json()["models"]],
                ["keep-model", "drop-model"],
            )

    def test_admin_settings_reload_populates_initially_empty_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps({"engine": {"backend": "stub", "models": {}}}),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))

            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "fresh-model": {
                                    "model_path": "/tmp/fresh",
                                    "enabled": False,
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["added_models"], ["fresh-model"])
            models = client.get("/v1/admin/models").json()["models"]
            self.assertEqual([model["name"] for model in models], ["fresh-model"])
            self.assertEqual(models[0]["runtime_state"], "unloaded")

    def test_admin_settings_reload_accepts_service_changes_and_keeps_restart_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "service": {"log_level": "info"},
                        "engine": {"backend": "stub", "models": {}},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))

            settings_path.write_text(
                json.dumps(
                    {
                        "service": {"log_level": "debug"},
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "new-model": {
                                    "model_path": "/tmp/new",
                                    "enabled": False,
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            first_response = client.post("/v1/admin/settings/reload")
            second_response = client.post("/v1/admin/settings/reload")

            self.assertEqual(first_response.status_code, 200)
            self.assertTrue(first_response.json()["service_restart_required"])
            self.assertEqual(first_response.json()["added_models"], ["new-model"])
            self.assertEqual(second_response.status_code, 200)
            self.assertTrue(second_response.json()["service_restart_required"])

    def test_admin_settings_reload_rereads_local_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            local_path = Path(tmpdir) / "local.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "engine": {
                            "backend": "stub",
                            "models": {
                                "local-model": {
                                    "model_path": "/tmp/base",
                                    "enabled": False,
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            local_path.write_text("{}", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {
                    "LLM_POOL_SETTINGS_PATH": str(settings_path),
                    "LLM_POOL_LOCAL_SETTINGS_PATH": str(local_path),
                },
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))
                local_path.write_text(
                    json.dumps(
                        {
                            "engine": {
                                "models": {
                                    "local-model": {"model_path": "/tmp/local"}
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                response = client.post("/v1/admin/settings/reload")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["updated_models"], ["local-model"])
            model = client.get("/v1/admin/models").json()["models"][0]
            self.assertEqual(model["definition"]["model_path"], "/tmp/local")

    def test_admin_settings_reload_supports_unload_reload_load_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            initial_payload = {
                "engine": {
                    "backend": "stub",
                    "models": {
                        "changed-model": {
                            "model_path": "/tmp/before",
                            "enabled": True,
                        },
                        "other-model": {
                            "model_path": "/tmp/other",
                            "enabled": True,
                        },
                    },
                }
            }
            settings_path.write_text(json.dumps(initial_payload), encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"LLM_POOL_SETTINGS_PATH": str(settings_path)},
                clear=False,
            ):
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                client = TestClient(main.create_app(settings_path))

            changed_payload = json.loads(json.dumps(initial_payload))
            changed_payload["engine"]["models"]["changed-model"]["model_path"] = "/tmp/after"
            settings_path.write_text(json.dumps(changed_payload), encoding="utf-8")

            unload_response = client.post("/v1/admin/models/changed-model/unload")
            reload_response = client.post("/v1/admin/settings/reload")
            load_response = client.post("/v1/admin/models/changed-model/load")

            self.assertEqual(unload_response.status_code, 200)
            self.assertEqual(reload_response.status_code, 200)
            self.assertEqual(load_response.status_code, 200)
            models = {
                model["name"]: model
                for model in client.get("/v1/admin/models").json()["models"]
            }
            self.assertEqual(models["changed-model"]["definition"]["model_path"], "/tmp/after")
            self.assertEqual(models["changed-model"]["runtime_state"], "loaded")
            self.assertEqual(models["other-model"]["runtime_state"], "loaded")

    def test_admin_gpu_memory_endpoint_returns_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "test-model": {"model_path": "/tmp/test-model", "enabled": true}\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous = os.environ.get("LLM_POOL_SETTINGS_PATH")
            os.environ["LLM_POOL_SETTINGS_PATH"] = str(settings_path)
            try:
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")

                class FakeEngine:
                    def admin_models_payload(self) -> dict[str, object]:
                        return {"models": []}

                    def admin_gpu_memory_payload(self) -> dict[str, object]:
                        return {
                            "gpus": [
                                {
                                    "index": 0,
                                    "name": "Test GPU",
                                    "used_mib": 1234,
                                    "total_mib": 24000,
                                    "used_over_total": "1234MiB / 24000MiB",
                                }
                            ],
                            "models": [
                                {
                                    "name": "test-model",
                                    "runtime_state": "loaded",
                                    "is_loaded": True,
                                    "vram_estimate_mib": 2048,
                                    "vram_estimate_source": "model_artifact_size",
                                }
                            ],
                            "error": None,
                        }

                    def load_model(self, model_name: str, load_request=None) -> dict[str, object]:
                        del model_name, load_request
                        raise AssertionError("load_model should not be called in this test")

                    def unload_model(self, model_name: str) -> dict[str, object]:
                        del model_name
                        raise AssertionError("unload_model should not be called in this test")

                    def complete(self, request):
                        del request
                        raise AssertionError("complete should not be called in this test")

                with mock.patch.object(main, "build_engine", return_value=FakeEngine()):
                    app = main.create_app(settings_path)
            finally:
                if previous is None:
                    os.environ.pop("LLM_POOL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_SETTINGS_PATH"] = previous

        client = TestClient(app)
        response = client.get("/v1/admin/gpu-memory")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["gpus"][0]["used_over_total"], "1234MiB / 24000MiB")
        self.assertEqual(payload["models"][0]["name"], "test-model")
        self.assertEqual(payload["models"][0]["vram_estimate_source"], "model_artifact_size")
        self.assertIsNone(payload["error"])

    def test_admin_models_endpoint_reports_replica_configuration(self) -> None:
        client = self._create_client(
            (
                "{\n"
                '  "engine": {\n'
                '    "backend": "stub",\n'
                '    "models": {\n'
                '      "replica-model": {\n'
                '        "model_path": "/tmp/replica-model",\n'
                '        "enabled": true,\n'
                '        "replicas": 3,\n'
                '        "replica_max": 4\n'
                "      }\n"
                "    }\n"
                "  }\n"
                "}\n"
            )
        )

        response = client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"models": ["replica-model"]})

        admin_response = client.get("/v1/admin/models")
        self.assertEqual(admin_response.status_code, 200)
        model = admin_response.json()["models"][0]
        self.assertEqual(model["name"], "replica-model")
        self.assertEqual(model["replicas"], 3)
        self.assertEqual(model["replica_max"], 4)
        self.assertEqual(model["loaded_replicas"], 3)

    def test_load_model_endpoint_loads_disabled_model_live(self) -> None:
        client = self._create_client()

        response = client.post("/v1/admin/models/disabled-model/load")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["name"], "disabled-model")
        self.assertEqual(payload["runtime_state"], "loaded")
        self.assertTrue(payload["is_loaded"])
        admin_response = client.get("/v1/admin/models")
        models = {item["name"]: item for item in admin_response.json()["models"]}
        self.assertEqual(models["disabled-model"]["runtime_state"], "loaded")

    def test_load_model_endpoint_forwards_optional_load_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "llama_cpp",\n'
                    '    "models": {\n'
                    '      "gguf-model": {"model_path": "/tmp/test.gguf", "enabled": false, "backend": "llama_cpp"}\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous = os.environ.get("LLM_POOL_SETTINGS_PATH")
            os.environ["LLM_POOL_SETTINGS_PATH"] = str(settings_path)
            try:
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")
                captured: dict[str, object] = {}

                class FakeEngine:
                    def admin_models_payload(self) -> dict[str, object]:
                        return {"models": []}

                    def admin_gpu_memory_payload(self) -> dict[str, object]:
                        return {"gpus": [], "models": [], "error": None}

                    def load_model(self, model_name: str, load_request=None) -> dict[str, object]:
                        captured["model_name"] = model_name
                        captured["load_request"] = load_request
                        return {
                            "name": model_name,
                            "resolved_backend": "llama_cpp",
                            "configured_enabled": False,
                            "runtime_state": "loaded",
                            "is_loaded": True,
                            "replicas": 2,
                            "replica_max": 3,
                            "loaded_replicas": 2,
                            "inflight_requests": 0,
                            "queue_depth": 0,
                            "runtime_inflight": 0,
                            "configured_target_inflight": 1,
                            "effective_target_inflight": 1,
                            "last_error": None,
                            "vram_estimate_mib": None,
                            "vram_estimate_source": "unavailable",
                            "load_constraints": {
                                "gguf_n_ctx": {"kind": "integer", "minimum": 1, "step": 1},
                                "gguf_flash_attn": {
                                    "kind": "enum",
                                    "default": "auto",
                                    "allowed_values": ["on", "off", "auto"],
                                    "examples": ["auto", "on", "off"],
                                },
                                "gguf_type_k": {
                                    "kind": "string_or_null",
                                    "format": "ggml_type_name",
                                    "default": "f16",
                                    "allowed_values": [
                                        "f32",
                                        "f16",
                                        "bf16",
                                        "q8_0",
                                        "q4_0",
                                        "q4_1",
                                        "iq4_nl",
                                        "q5_0",
                                        "q5_1",
                                    ],
                                    "examples": ["f16", "q8_0", "q4_0"],
                                },
                                "gguf_type_v": {
                                    "kind": "string_or_null",
                                    "format": "ggml_type_name",
                                    "default": "f16",
                                    "allowed_values": [
                                        "f32",
                                        "f16",
                                        "bf16",
                                        "q8_0",
                                        "q4_0",
                                        "q4_1",
                                        "iq4_nl",
                                        "q5_0",
                                        "q5_1",
                                    ],
                                    "examples": ["f16", "q8_0", "q4_0"],
                                },
                            },
                            "load_recommendations": {
                                "gguf_cache_type_pairs": {
                                    "kind": "pair_presets",
                                    "fields": ["gguf_type_k", "gguf_type_v"],
                                    "recommended_pairs": [
                                        {
                                            "label": "f16/f16",
                                            "gguf_type_k": "f16",
                                            "gguf_type_v": "f16",
                                        },
                                        {
                                            "label": "q8_0/q8_0",
                                            "gguf_type_k": "q8_0",
                                            "gguf_type_v": "q8_0",
                                        },
                                        {
                                            "label": "q4_0/q4_0",
                                            "gguf_type_k": "q4_0",
                                            "gguf_type_v": "q4_0",
                                        },
                                    ],
                                    "notes": [
                                        "Service-curated presets for GGUF cache types.",
                                        "Prefer symmetric GGUF K/V pairs by default; asymmetric pairs may reduce or disable GPU offload in upstream llama.cpp.",
                                    ],
                                }
                            },
                            "load_override": {
                                "target_inflight": 4,
                                "gguf_n_ctx": 32768,
                                "gguf_flash_attn": "auto",
                                "gguf_type_k": "q8_0",
                                "gguf_type_v": "q4_0",
                            },
                            "definition": {
                                "model_path": "/tmp/test.gguf",
                                "backend": "llama_cpp",
                                "enabled": False,
                                "gguf_n_ctx": 4096,
                                "gguf_flash_attn": "auto",
                                "gguf_n_gpu_layers": -1,
                                "gguf_type_k": None,
                                "gguf_type_v": None,
                            },
                        }

                    def unload_model(self, model_name: str) -> dict[str, object]:
                        del model_name
                        raise AssertionError("unload_model should not be called in this test")

                    def complete(self, request):
                        del request
                        raise AssertionError("complete should not be called in this test")

                with mock.patch.object(main, "build_engine", return_value=FakeEngine()):
                    app = main.create_app(settings_path)
            finally:
                if previous is None:
                    os.environ.pop("LLM_POOL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_SETTINGS_PATH"] = previous

        client = TestClient(app)
        response = client.post(
            "/v1/admin/models/gguf-model/load",
            json={
                "replicas": 2,
                "target_inflight": 4,
                "gguf_n_ctx": 32768,
                "gguf_flash_attn": "auto",
                "gguf_type_k": "q8_0",
                "gguf_type_v": "q4_0",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured["model_name"], "gguf-model")
        self.assertEqual(captured["load_request"].replicas, 2)
        self.assertEqual(captured["load_request"].target_inflight, 4)
        self.assertEqual(captured["load_request"].gguf_n_ctx, 32768)
        self.assertEqual(captured["load_request"].gguf_flash_attn, "auto")
        self.assertEqual(captured["load_request"].gguf_type_k, "q8_0")
        self.assertEqual(captured["load_request"].gguf_type_v, "q4_0")
        self.assertEqual(response.json()["loaded_replicas"], 2)
        self.assertEqual(
            response.json()["load_override"],
            {
                "target_inflight": 4,
                "gguf_n_ctx": 32768,
                "gguf_flash_attn": "auto",
                "gguf_type_k": "q8_0",
                "gguf_type_v": "q4_0",
            },
        )

    def test_load_model_endpoint_rejects_unknown_model(self) -> None:
        client = self._create_client()

        response = client.post("/v1/admin/models/missing-model/load")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            {"code": "unknown_model", "model": "missing-model"},
        )

    def test_load_model_endpoint_reports_backend_load_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "settings.json"
            settings_path.write_text(
                (
                    "{\n"
                    '  "engine": {\n'
                    '    "backend": "stub",\n'
                    '    "models": {\n'
                    '      "enabled-model": {"model_path": "/tmp/enabled-model", "enabled": true},\n'
                    '      "broken-model": {"model_path": "/tmp/broken-model", "enabled": false}\n'
                    "    }\n"
                    "  }\n"
                    "}\n"
                ),
                encoding="utf-8",
            )
            previous = os.environ.get("LLM_POOL_SETTINGS_PATH")
            os.environ["LLM_POOL_SETTINGS_PATH"] = str(settings_path)
            try:
                sys.modules.pop("app.main", None)
                main = importlib.import_module("app.main")

                class FakeFailingEngine:
                    def admin_models_payload(self) -> dict[str, object]:
                        return {"models": []}

                    def load_model(self, model_name: str, load_request=None) -> dict[str, object]:
                        del load_request
                        raise RuntimeError(f"failed:{model_name}")

                    def complete(self, request):
                        del request
                        raise AssertionError("complete should not be called in this test")

                with mock.patch.object(main, "build_engine", return_value=FakeFailingEngine()):
                    app = main.create_app(settings_path)
            finally:
                if previous is None:
                    os.environ.pop("LLM_POOL_SETTINGS_PATH", None)
                else:
                    os.environ["LLM_POOL_SETTINGS_PATH"] = previous

        client = TestClient(app)
        response = client.post("/v1/admin/models/broken-model/load")

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            {
                "code": "model_load_failed",
                "model": "broken-model",
                "message": "failed:broken-model",
            },
        )

    def test_load_model_rejects_unknown_fields_before_dispatch(self) -> None:
        from app.engine import ModelRouterEngine

        with self._create_client() as client, mock.patch.object(ModelRouterEngine, "load_model") as load:
            for field, value in (
                ("exllama_cache_size", 16384),
                ("exllama_cache_quant", None),
                ("exllama_cache_k_bits", 8),
                ("exllama_cache_v_bits", 4),
                ("exllama_max_rq_tokens", 2048),
                ("unknown_option", 1),
            ):
                for options in ({field: value}, {field: value, "replicas": 1}):
                    with self.subTest(options=options):
                        response = client.post("/v1/admin/models/disabled-model/load", json=options)
                        self.assertEqual(response.status_code, 422, response.text)
                        error = response.json()["detail"][0]
                        self.assertEqual(error["loc"], ["body", field])
                        self.assertEqual(error["type"], "extra_forbidden")
            load.assert_not_called()
            models = client.get("/v1/admin/models").json()["models"]
            disabled = next(model for model in models if model["name"] == "disabled-model")
            self.assertEqual(disabled["runtime_state"], "unloaded")

    def test_load_model_endpoint_reports_invalid_load_request(self) -> None:
        from app.engine import VllmServeEngine

        model = {"backend": "vllm_serve", "vllm_model": "/tmp/test-model", "enabled": False}
        settings = json.dumps({"engine": {"models": {"local": model}}})
        path = "/v1/admin/models/local"
        runtime = mock.Mock(spec=["close", "context_window"], context_window=4096)
        with (
            mock.patch.object(VllmServeEngine, "_build_runtime", return_value=runtime) as build,
            mock.patch("app.engine.router._query_primary_gpu_used_mib", return_value=None),
            mock.patch("app.engine.router._empty_cuda_allocator_cache"),
            self._create_client(settings) as client,
        ):
            response = client.post(path + "/load", json={"llama_server_n_ctx": 4096})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["detail"], {
                "code": "invalid_load_request",
                "model": "local",
                "message": "unsupported load override for vllm_serve backend: llama_server_n_ctx",
            })
            entry = client.get("/v1/admin/models").json()["models"][0]
            self.assertEqual(entry["runtime_state"], "unloaded")
            self.assertEqual(entry["load_override"], {})
            build.assert_not_called()

            retry = client.post(path + "/load")
            self.assertEqual(retry.status_code, 200, retry.text)
            self.assertEqual(retry.json()["runtime_state"], "loaded")
            build.assert_called_once()
            self.assertEqual(client.post(path + "/unload").json()["runtime_state"], "unloaded")
            runtime.close.assert_called_once()

            response = client.post(path + "/load", json={"vllm_max_model_len": 8192})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["load_override"], {"vllm_max_model_len": 8192})
            self.assertEqual(build.call_args.args[1].vllm_max_model_len, 8192)

    def test_unload_model_endpoint_unloads_loaded_model(self) -> None:
        client = self._create_client(
            (
                "{\n"
                '  "engine": {\n'
                '    "backend": "stub",\n'
                '    "models": {\n'
                    '      "first-model": {"model_path": "/tmp/first-model", "enabled": true},\n'
                    '      "second-model": {"model_path": "/tmp/second-model", "enabled": true}\n'
                "    }\n"
                "  }\n"
                "}\n"
            )
        )

        response = client.post("/v1/admin/models/second-model/unload")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["name"], "second-model")
        self.assertEqual(payload["runtime_state"], "unloaded")
        self.assertFalse(payload["is_loaded"])
        inference_response = client.post(
            "/v1/responses",
            json={"model": "second-model", "input": "Hello", "stream": False},
        )
        self.assertEqual(inference_response.status_code, 409)
        self.assertEqual(
            inference_response.json()["detail"],
            {"code": "model_not_loaded", "model": "second-model"},
        )


if __name__ == "__main__":
    unittest.main()
