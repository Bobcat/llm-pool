from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import importlib.util
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import signal
import socket
import sys
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

if HAS_PYDANTIC:
    from app.config import AppSettings
    from app.config import DecodingDefaults
    from app.config import EngineSettings
    from app.config import ModelSettings
    import app.engine.vllm_serve as vllm_serve_module
    from app.engine.chat_stream import _abort_stream_socket
    from app.engine.scheduler import CancellationToken
    from app.schemas import AudioContent
    from app.schemas import AudioUrlSpec
    from app.schemas import DecodingParams
    from app.schemas import ImageContent
    from app.schemas import ImageUrlSpec
    from app.schemas import ResponseRequest
    from app.schemas import TextContent


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class FakeStreamingResponse:
    def __init__(self, events: list[dict[str, object] | str]) -> None:
        self._events = events
        self.closed = False

    def __iter__(self):
        for event in self._events:
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n".encode("utf-8")
            yield b"\n"

    def close(self) -> None:
        self.closed = True


class BlockingStreamingResponse:
    def __init__(self, first_event: dict[str, object]) -> None:
        self._first_event = first_event
        self.first_sent = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        yield f"data: {json.dumps(self._first_event)}\n".encode("utf-8")
        yield b"\n"
        self.first_sent.set()
        self.closed.wait(timeout=2.0)
        raise OSError("response closed")

    def close(self) -> None:
        self.closed.set()


class RawStreamingResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __iter__(self):
        yield from self._lines

    def close(self) -> None:
        pass


class TimeoutStreamingResponse(FakeStreamingResponse):
    def __iter__(self):
        yield b'data: {"choices": [{"delta": {"content": "partial"}}]}\n'
        yield b"\n"
        raise socket.timeout("idle timeout")


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class VllmServeEngineTests(unittest.TestCase):
    @staticmethod
    def _engine():
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        engine._models = {
            "gemma4": mock.Mock(
                remote_model="gemma4",
                context_window=None,
                config=ModelSettings(model_path=None, backend="vllm_serve"),
            )
        }
        return engine

    def test_sends_a_system_message_only_for_instructions(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(vllm_serve_module.VllmServeEngine)
        for instructions in (None, ""):
            request = ResponseRequest(model="m", input="Hello", instructions=instructions)
            self.assertEqual(engine._chat_messages(request), [{"role": "user", "content": "Hello"}])
        request = ResponseRequest(model="m", input="Hello", instructions=" ")
        self.assertEqual(
            engine._chat_messages(request),
            [{"role": "system", "content": " "}, {"role": "user", "content": "Hello"}],
        )

    @staticmethod
    def _fake_open_stream(upstream, captured: dict[str, object] | None = None):
        @contextmanager
        def open_stream(_runtime, payload, cancellation):
            if captured is not None:
                captured["payload"] = payload
            cancel = upstream.close
            cancellation.set_callback(cancel)
            try:
                yield upstream
            finally:
                cancellation.clear_callback(cancel)
                upstream.close()

        return open_stream

    def test_stream_abort_shuts_down_socket(self) -> None:
        upstream_socket = mock.Mock(spec=socket.socket)
        operations: list[str] = []
        upstream_socket.shutdown.side_effect = lambda how: operations.append(
            f"shutdown:{how}"
        )

        _abort_stream_socket(upstream_socket)

        self.assertEqual(operations, [f"shutdown:{socket.SHUT_RDWR}"])

    def test_stream_abort_logs_when_connection_has_no_socket(self) -> None:
        with self.assertLogs("llm_pool.engine", level="WARNING") as logs:
            _abort_stream_socket(None)

        self.assertIn("connection has no active socket", "\n".join(logs.output))

    def test_stream_forwards_incremental_multimodal_deltas_and_usage(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="gemma4",
            context_window=20480,
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="gemma4_template",
                enable_thinking=False,
            ),
        )
        engine._models = {"gemma4": runtime}
        upstream = FakeStreamingResponse(
            [
                {
                    "id": "chat-1",
                    "model": "gemma4",
                    "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 0},
                },
                {
                    "id": "chat-1",
                    "choices": [{"index": 0, "delta": {"reasoning": "Check."}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                },
                {
                    "id": "chat-1",
                    "choices": [{"index": 0, "delta": {"content": "Hel"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                },
                {
                    "id": "chat-1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "lo"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
                {
                    "id": "chat-1",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 10, "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "completion_tokens_details": {"reasoning_tokens": 1},
                    },
                },
                "[DONE]",
            ]
        )
        captured: dict[str, object] = {}

        events = []
        request = ResponseRequest(
            model="gemma4",
            input=[
                TextContent(text="Describe this."),
                ImageContent(image_url=ImageUrlSpec(url="data:image/png;base64,abc")),
            ],
            thinking="disabled",
            decoding=DecodingParams(
                temperature=0.0,
                top_k=1,
                top_p=1.0,
                max_tokens=4096,
            ),
        )
        def emit(event) -> bool:
            events.append(event)
            return True

        with mock.patch.object(
            engine,
            "_open_stream",
            side_effect=self._fake_open_stream(upstream, captured),
        ):
            result = engine.stream(request, emit, CancellationToken())

        payload = captured["payload"]
        self.assertTrue(payload["stream"])
        self.assertEqual(
            payload["stream_options"],
            {"include_usage": True, "continuous_usage_stats": True},
        )
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["top_k"], 1)
        self.assertEqual(payload["top_p"], 1.0)
        self.assertEqual(payload["max_tokens"], 4096)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["messages"][0]["content"][1]["type"], "image_url")
        self.assertEqual(
            [(event.type, event.delta) for event in events],
            [
                ("reasoning_text.delta", "Check."),
                ("output_text.delta", "Hel"),
                ("output_text.delta", "lo"),
            ],
        )
        self.assertEqual(result.text, "Hello")
        self.assertEqual(result.reasoning_text, "Check.")
        self.assertEqual(result.metrics.engine_prompt_tokens, 10)
        self.assertEqual(result.metrics.engine_context_window, 20480)
        self.assertEqual(result.metrics.engine_cached_prompt_tokens, 0)
        self.assertEqual(result.metrics.engine_output_tokens, 3)
        self.assertEqual(result.metrics.engine_reasoning_tokens, 1)
        self.assertEqual(result.metrics.engine_finish_reason, "stop")
        self.assertEqual(
            result.metadata["upstream_response"]["choices"][0]["finish_reason"],
            "stop",
        )
        self.assertTrue(upstream.closed)

    def test_cancelling_stream_closes_upstream_and_returns_partial_metrics(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.config = replace(runtime.config, vllm_serve_return_prompt_text=True)
        upstream = BlockingStreamingResponse(
            {
                "id": "chat-1",
                "prompt_text": "private",
                "choices": [{"index": 0, "delta": {"content": "partial"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            }
        )
        cancellation = CancellationToken()
        result_holder: dict[str, object] = {}

        def run_stream() -> None:
            with mock.patch.object(
                engine,
                "_open_stream",
                side_effect=self._fake_open_stream(upstream),
            ):
                result_holder["result"] = engine.stream(
                    ResponseRequest(model="gemma4", input="Hello", stream=True, return_prompt_text=True),
                    lambda event: True,
                    cancellation,
                )

        worker = threading.Thread(target=run_stream)
        worker.start()
        self.assertTrue(upstream.first_sent.wait(timeout=1.0))

        cancellation.cancel()
        worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertTrue(upstream.closed.is_set())
        result = result_holder["result"]
        self.assertEqual(result.text, "partial")
        self.assertEqual(result.metrics.engine_prompt_tokens, 8)
        self.assertEqual(result.metrics.engine_output_tokens, 2)
        self.assertEqual(result.metrics.engine_finish_reason, "cancelled")
        self.assertNotIn("prompt_text", result.metadata)

    def test_only_a_valid_first_prompt_survives_the_stream(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.config = replace(runtime.config, vllm_serve_return_prompt_text=True)
        request = ResponseRequest(model="gemma4", input="Hello", stream=True, return_prompt_text=True)
        limit = "é" * (1024 * 1024)
        for value in (None, "", 3, ["text"], {"secret": True}, "\ud800", limit, limit + "a"):
            with self.subTest(kind=type(value), length=len(value) if isinstance(value, str) else None):
                first = {"choices": [{"delta": {"role": "assistant"}}]}
                if value is not None:
                    first["prompt_text"] = value
                upstream = FakeStreamingResponse([
                    first,
                    {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}], "prompt_text": "late"},
                    {"choices": [], "usage": {"prompt_tokens": 2}, "prompt_text": None},
                    "[DONE]",
                ])
                with mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(upstream)) as opened:
                    result = engine.stream(request, lambda event: True, CancellationToken())
                opened.assert_called_once()
                self.assertEqual(result.text, "OK")
                self.assertNotIn("prompt_text", result.metadata["upstream_response"])
                if value == limit:
                    self.assertEqual(result.metadata["prompt_text"], limit)
                else:
                    self.assertNotIn("prompt_text", result.metadata)

    def test_non_streaming_request_ignores_prompt_opt_in(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.config = replace(runtime.config, vllm_serve_return_prompt_text=True)
        upstream = {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "prompt_text": "private"}
        with mock.patch.object(engine, "_post_json", return_value=upstream) as post:
            result = engine.complete(ResponseRequest(model="gemma4", input="Hello", return_prompt_text=True))
        self.assertNotIn("return_prompt_text", post.call_args.args[1])
        self.assertNotIn("prompt_text", result.metadata)
        self.assertNotIn("prompt_text", result.metadata["upstream_response"])

    def test_stream_parallel_flag_defaults_to_false_and_is_only_sent_with_tools(self) -> None:
        engine = self._engine()
        definition = {
            "type": "function",
            "function": {"name": "search", "description": "Search", "parameters": {}},
        }
        with self.assertRaisesRegex(ValueError, "tool_choice"):
            ResponseRequest(model="gemma4", input="Hello", tools=[definition], tool_choice="required")
        for options, tools in (
            ({}, [definition]),
            ({"parallel_tool_calls": False}, [definition]),
            ({"tool_choice": "none"}, [definition]),
            ({"parallel_tool_calls": True, "tool_choice": "none"}, []),
        ):
            with self.subTest(options=options, has_tools=bool(tools)):
                request = ResponseRequest(model="gemma4", input="Hello", stream=True, tools=tools, **options)
                upstream = FakeStreamingResponse([
                    {"choices": [{"delta": {"content": "Hello"}, "finish_reason": "stop"}]},
                    "[DONE]",
                ])
                captured = {}
                with mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(upstream, captured)):
                    engine.stream(request, lambda _event: True, CancellationToken())

                payload = captured["payload"]
                if tools:
                    self.assertEqual(payload["tools"], tools)
                    self.assertEqual(payload["tool_choice"], options.get("tool_choice", "auto"))
                    self.assertIs(payload["parallel_tool_calls"], False)
                else:
                    self.assertTrue({"tools", "tool_choice", "parallel_tool_calls"}.isdisjoint(payload))

    def test_stream_assembles_interleaved_tool_calls_and_accepts_both_results(self) -> None:
        engine = self._engine()
        captured = {}
        definition = {
            "type": "function",
            "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object"}},
        }
        request = ResponseRequest(
            model="gemma4", input="Search the web", tools=[definition], stream=True,
            parallel_tool_calls=True,
        )
        upstream = FakeStreamingResponse([
            {"choices": [{"delta": {"tool_calls": [
                {"index": 1, "id": "call_2", "type": "function",
                 "function": {"name": "web_search", "arguments": '{"query": '}},
                {"index": 0, "id": "call_1", "type": "function",
                 "function": {"name": "web_search", "arguments": '{"query": '}},
            ]}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 1, "function": {"arguments": '"match"}'}},
                {"index": 0, "function": {"arguments": '"weather"}'}},
            ]}, "finish_reason": "tool_calls"}]},
            "[DONE]",
        ])
        with mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(upstream, captured)):
            result = engine.stream(request, lambda event: self.fail("Unexpected text delta"), CancellationToken())

        self.assertEqual(captured["payload"]["tools"], [definition])
        self.assertEqual(captured["payload"]["tool_choice"], "auto")
        self.assertIs(captured["payload"]["parallel_tool_calls"], True)
        self.assertEqual(
            [(call.id, call.function.name, json.loads(call.function.arguments)) for call in result.tool_calls],
            [("call_1", "web_search", {"query": "weather"}), ("call_2", "web_search", {"query": "match"})],
        )

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Current turn context"},
            {"role": "user", "content": "Search the web"},
            {"role": "assistant", "content": "", "reasoning_content": "Check both.",
             "tool_calls": [call.model_dump() for call in result.tool_calls]},
            {"role": "tool", "tool_call_id": "call_1", "content": "weather results"},
            {"role": "tool", "tool_call_id": "call_2", "content": "match results"},
        ]
        continuation = ResponseRequest(
            model="gemma4", instructions="Answer briefly.", messages=messages, stream=True,
        )
        payload = engine._chat_messages(continuation)
        messages[4]["reasoning"] = messages[4].pop("reasoning_content")
        self.assertEqual(payload, [{"role": "system", "content": "Answer briefly."}, *messages])

    def test_length_discards_even_complete_looking_calls_and_keeps_only_an_offered_name(self):
        engine = self._engine()
        request = ResponseRequest(model="gemma4", input="Search", stream=True,
                                  tools=[{"function": {"name": "search", "description": "Search", "parameters": {}}}])
        for name, expected in (("search", "search"), ("private", "unknown")):
            calls = [{"index": 0, "id": "a", "function": {"name": "search", "arguments": "{}"}},
                     {"index": 1, "id": "b", "function": {"name": name, "arguments": '{"private":'}}]
            source = FakeStreamingResponse([{"choices": [{"delta": {"tool_calls": calls},
                                                          "finish_reason": "length"}]}, "[DONE]"])
            with mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(source)):
                result = engine.stream(request, lambda _: True, CancellationToken())
            self.assertEqual(result.discarded_tool, expected)
            self.assertFalse(result.tool_calls)
            self.assertNotIn("private", repr(result))

    def test_muse_length_checks_the_last_recipient_only_and_never_returns_tokens(self):
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.config = replace(runtime.config, vllm_serve_extra_args=("--tool-call-parser", "muse"))
        runtime.base_url, runtime.api_key = "http://127.0.0.1:1111/v1", None
        request = ResponseRequest(model="gemma4", input="Test", stream=True,
                                  tools=[{"function": {"name": "bash", "description": "Run a command", "parameters": {}}}])
        header = "to=bash<|message|><atem:function_calls>"
        for decoded, expected in ((header + "private", "bash"),
                                  ('assistant to=bash<|message|><atem:invoke name="bash">private', "bash"),
                                  ("Ik maak het bestand." + header, "bash"),
                                  ("<|eom|>" + header, "bash"),
                                  ('to=tool<|message|><atem:invoke name="bash">', "unknown"),
                                  ("to=bash.bash<|message|><atem:function_calls>", "unknown"),
                                  ("to=user<|message|><atem:function_calls>", None),
                                  ("to=self<|message|><atem:function_calls>", None),
                                  (header + "private<|eom|><|start|>assistant to=user<|message|>Text", None),
                                  ("to=user<|message|>I will run Bash", None)):
            source = FakeStreamingResponse([
                {"choices": [{"delta": {}, "token_ids": [12345]}]},
                {"choices": [{"delta": {}, "token_ids": [67890], "finish_reason": "length"}]}, "[DONE]",
            ])
            captured = {}
            with (mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(source, captured)),
                  mock.patch.object(vllm_serve_module, "urlopen", return_value=FakeResponse({"prompt": decoded})) as post):
                result = engine.stream(request, lambda _: True, CancellationToken())
            self.assertTrue(captured["payload"]["return_token_ids"])
            self.assertEqual(json.loads(post.call_args.args[0].data)["tokens"], [12345, 67890])
            self.assertEqual(result.discarded_tool, expected)
            self.assertFalse(result.tool_calls)
            self.assertNotIn("private", repr(result))
            self.assertNotIn("12345", repr(result))

    def test_reasoning_survives_a_discarded_call_without_inventing_a_tool_message(self):
        message = vllm_serve_module.Message(role="assistant", content="Checking.", reasoning_content="Plan")
        self.assertEqual(self._engine()._message_payload(message),
                         {"role": "assistant", "content": "Checking.", "reasoning": "Plan"})

    def test_stream_rejects_invalid_tool_fragments_and_duplicate_ids(self) -> None:
        request = ResponseRequest(
            model="gemma4", input="Search", stream=True,
            tools=[{"function": {"name": "search", "description": "Search", "parameters": {}}}],
        )
        call = {"index": 0, "id": "call_1", "function": {"name": "search", "arguments": "{}"}}
        for fragments in (
            [{"index": "0"}],
            [{"index": 0, "function": {"name": "search", "arguments": "{}"}}],
            [call, {**call, "index": 1}],
        ):
            with self.subTest(fragments=fragments):
                engine = self._engine()
                upstream = FakeStreamingResponse([
                    {"choices": [{"delta": {"tool_calls": fragments}, "finish_reason": "tool_calls"}]},
                    "[DONE]",
                ])
                with mock.patch.object(engine, "_open_stream", side_effect=self._fake_open_stream(upstream)):
                    with self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info:
                        engine.stream(request, lambda _event: True, CancellationToken())
                self.assertEqual(exc_info.exception.status_code, 502)
                self.assertEqual(exc_info.exception.code, "vllm_serve_response_parse_failure")

    def test_stream_deltas_concatenate_to_trimmed_output_text(self) -> None:
        engine = self._engine()
        upstream = FakeStreamingResponse(
            [
                {"choices": [{"delta": {"content": "\n\n"}}]},
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "\n"}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {
                    "choices": [
                        {
                            "delta": {"content": " \n"},
                            "finish_reason": "stop",
                        }
                    ]
                },
                "[DONE]",
            ]
        )
        deltas: list[str] = []

        with mock.patch.object(
            engine,
            "_open_stream",
            side_effect=self._fake_open_stream(upstream),
        ):
            result = engine.stream(
                ResponseRequest(model="gemma4", input="Hello", stream=True),
                lambda event: deltas.append(event.delta) or True,
                CancellationToken(),
            )

        self.assertEqual("".join(deltas), result.text)
        self.assertEqual(result.text, "Hello \nworld")

    def test_stream_reasoning_only_allows_thinking_limit_or_closed_tools(self) -> None:
        tools = [{"function": {"name": "find", "description": "Find", "parameters": {}}}]
        cases = (
            ("enabled", "length", [], "auto", False),
            ("enabled", "stop", [], "auto", True),
            ("default", "length", [], "auto", True),
            ("default", "stop", [], "auto", True),
            ("enabled", "stop", tools, "auto", True),
            ("enabled", "stop", tools, "none", False),
            ("enabled", "stop", [], "none", True),
            ("enabled", "content_filter", tools, "none", True),
        )
        for thinking, finish_reason, definitions, choice, should_raise in cases:
            with self.subTest(thinking=thinking, finish_reason=finish_reason, tools=bool(definitions), choice=choice):
                engine = self._engine()
                upstream = FakeStreamingResponse(
                    [
                        {
                            "choices": [
                                {
                                    "delta": {"reasoning": "Still thinking."},
                                    "finish_reason": finish_reason,
                                }
                            ]
                        },
                        "[DONE]",
                    ]
                )
                request = ResponseRequest(
                    model="gemma4",
                    input="Hello",
                    stream=True,
                    thinking=thinking,
                    tools=definitions,
                    tool_choice=choice,
                )
                patch = mock.patch.object(
                    engine,
                    "_open_stream",
                    side_effect=self._fake_open_stream(upstream),
                )
                if should_raise:
                    with patch, self.assertRaises(vllm_serve_module.BackendExecutionError):
                        engine.stream(request, lambda event: True, CancellationToken())
                else:
                    with patch:
                        result = engine.stream(
                            request,
                            lambda event: True,
                            CancellationToken(),
                        )
                    self.assertEqual(result.text, "")
                    self.assertEqual(result.reasoning_text, "Still thinking.")

    def test_cancelling_after_reasoning_returns_partial_cancelled_result(self) -> None:
        engine = self._engine()
        upstream = FakeStreamingResponse(
            [
                {
                    "choices": [{"delta": {"reasoning": "Still thinking."}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
                "[DONE]",
            ]
        )
        cancellation = CancellationToken()

        def emit(event) -> bool:
            cancellation.cancel()
            return True

        with mock.patch.object(
            engine,
            "_open_stream",
            side_effect=self._fake_open_stream(upstream),
        ):
            result = engine.stream(
                ResponseRequest(
                    model="gemma4",
                    input="Hello",
                    stream=True,
                    thinking="enabled",
                ),
                emit,
                cancellation,
            )

        self.assertEqual(result.text, "")
        self.assertEqual(result.reasoning_text, "Still thinking.")
        self.assertEqual(result.metrics.engine_prompt_tokens, 10)
        self.assertEqual(result.metrics.engine_output_tokens, 3)
        self.assertEqual(result.metrics.engine_finish_reason, "cancelled")

    def test_abort_during_real_http_send_returns_cancelled_without_request(self) -> None:
        request_received = threading.Event()

        class RequestHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                request_received.set()

            def log_message(self, format, *args) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        runtime.timeout_s = 5.0
        runtime.api_key = None
        cancellation = CancellationToken()

        def cancel_at_send(event, *args) -> None:
            del args
            if event == "http.client.send" and not cancellation.cancelled:
                cancellation.cancel()

        try:
            with mock.patch.object(sys, "audit", side_effect=cancel_at_send):
                result = engine.stream(
                    ResponseRequest(model="gemma4", input="Hello", stream=True),
                    lambda event: True,
                    cancellation,
                )

            self.assertEqual(result.metrics.engine_finish_reason, "cancelled")
            self.assertFalse(request_received.wait(timeout=0.1))
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)

    def test_stream_maps_upstream_error_event(self) -> None:
        engine = self._engine()
        upstream = FakeStreamingResponse(
            [{"error": {"message": "context length exceeded"}}, "[DONE]"]
        )

        with (
            mock.patch.object(
                engine,
                "_open_stream",
                side_effect=self._fake_open_stream(upstream),
            ),
            self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info,
        ):
            engine.stream(
                ResponseRequest(model="gemma4", input="Hello", stream=True),
                lambda event: True,
                CancellationToken(),
            )

        self.assertEqual(exc_info.exception.code, "vllm_serve_error")
        self.assertEqual(exc_info.exception.status_code, 502)
        self.assertEqual(exc_info.exception.message, "context length exceeded")

    def test_stream_rejects_malformed_sse_payloads(self) -> None:
        cases = (
            ("invalid JSON", ["{"]),
            ("non-object JSON", ["[]"]),
            ("non-object choice", [{"choices": ["bad"]}]),
            (
                "missing finish reason",
                [{"choices": [{"delta": {"content": "complete"}}]}, "[DONE]"],
            ),
            (
                "missing final event",
                [{"choices": [{"delta": {"content": "partial"}, "finish_reason": "stop"}]}],
            ),
        )
        for label, events in cases:
            with self.subTest(label=label):
                engine = self._engine()
                upstream = FakeStreamingResponse(events)
                with (
                    mock.patch.object(
                        engine,
                        "_open_stream",
                        side_effect=self._fake_open_stream(upstream),
                    ),
                    self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info,
                ):
                    engine.stream(
                        ResponseRequest(model="gemma4", input="Hello", stream=True),
                        lambda event: True,
                        CancellationToken(),
                    )
                self.assertEqual(
                    exc_info.exception.code,
                    "vllm_serve_response_parse_failure",
                )

    def test_stream_rejects_invalid_utf8(self) -> None:
        engine = self._engine()
        upstream = RawStreamingResponse([b"data: \xff\n", b"\n"])

        with (
            mock.patch.object(
                engine,
                "_open_stream",
                side_effect=self._fake_open_stream(upstream),
            ),
            self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info,
        ):
            engine.stream(
                ResponseRequest(model="gemma4", input="Hello", stream=True),
                lambda event: True,
                CancellationToken(),
            )

        self.assertEqual(
            exc_info.exception.code,
            "vllm_serve_response_parse_failure",
        )

    def test_stream_maps_midstream_idle_timeout(self) -> None:
        engine = self._engine()
        upstream = TimeoutStreamingResponse([])

        with (
            mock.patch.object(
                engine,
                "_open_stream",
                side_effect=self._fake_open_stream(upstream),
            ),
            self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info,
        ):
            engine.stream(
                ResponseRequest(model="gemma4", input="Hello", stream=True),
                lambda event: True,
                CancellationToken(),
            )

        self.assertEqual(exc_info.exception.code, "vllm_serve_timeout")

    def test_cancellation_interrupts_wait_for_response_headers(self) -> None:
        request_started = threading.Event()
        release_handler = threading.Event()

        class DelayedHeadersHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(content_length)
                request_started.set()
                release_handler.wait(timeout=2.0)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except OSError:
                    pass

            def log_message(self, format, *args) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), DelayedHeadersHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        try:
            engine = self._engine()
            runtime = engine._models["gemma4"]
            runtime.base_url = f"http://127.0.0.1:{server.server_port}/v1"
            runtime.timeout_s = 5.0
            runtime.api_key = None
            cancellation = CancellationToken()
            result_holder: dict[str, object] = {}

            def run_stream() -> None:
                result_holder["result"] = engine.stream(
                    ResponseRequest(model="gemma4", input="Hello", stream=True),
                    lambda event: True,
                    cancellation,
                )

            worker = threading.Thread(target=run_stream)
            worker.start()
            self.assertTrue(request_started.wait(timeout=1.0))

            started = time.perf_counter()
            cancellation.cancel()
            worker.join(timeout=1.0)

            self.assertFalse(worker.is_alive())
            self.assertLess(time.perf_counter() - started, 1.0)
            self.assertEqual(
                result_holder["result"].metrics.engine_finish_reason,
                "cancelled",
            )
        finally:
            release_handler.set()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)

    def test_cancellation_interrupts_real_blocked_stream_reader(self) -> None:
        first_chunk_sent = threading.Event()
        release_handler = threading.Event()

        class StalledStreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(content_length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk = (
                    b'data: {"choices": [{"delta": {"content": "partial"}}]}\n\n'
                )
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                self.wfile.write(chunk + b"\r\n")
                self.wfile.flush()
                first_chunk_sent.set()
                release_handler.wait(timeout=2.0)

            def log_message(self, format, *args) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), StalledStreamHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        try:
            engine = self._engine()
            runtime = engine._models["gemma4"]
            runtime.base_url = f"http://127.0.0.1:{server.server_port}/v1"
            runtime.timeout_s = 5.0
            runtime.api_key = None
            cancellation = CancellationToken()
            delta_received = threading.Event()
            result_holder: dict[str, object] = {}

            def emit(event) -> bool:
                delta_received.set()
                return True

            def run_stream() -> None:
                result_holder["result"] = engine.stream(
                    ResponseRequest(model="gemma4", input="Hello", stream=True),
                    emit,
                    cancellation,
                )

            worker = threading.Thread(target=run_stream)
            worker.start()
            self.assertTrue(first_chunk_sent.wait(timeout=1.0))
            self.assertTrue(delta_received.wait(timeout=1.0))

            started = time.perf_counter()
            cancellation.cancel()
            worker.join(timeout=1.0)

            self.assertFalse(worker.is_alive())
            self.assertLess(time.perf_counter() - started, 1.0)
            self.assertEqual(result_holder["result"].text, "partial")
            self.assertEqual(
                result_holder["result"].metrics.engine_finish_reason,
                "cancelled",
            )
        finally:
            release_handler.set()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)

    def test_stream_maps_upstream_http_error(self) -> None:
        class RejectedStreamHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(content_length)
                body = json.dumps(
                    {"error": {"message": "This model's maximum context length is 20480 tokens."}}
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), RejectedStreamHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        try:
            engine = self._engine()
            runtime = engine._models["gemma4"]
            runtime.base_url = f"http://127.0.0.1:{server.server_port}/v1"
            runtime.timeout_s = 5.0
            runtime.api_key = None

            with self.assertRaises(vllm_serve_module.BackendExecutionError) as exc_info:
                engine.stream(
                    ResponseRequest(model="gemma4", input="Hello", stream=True),
                    lambda event: True,
                    CancellationToken(),
                )

            self.assertEqual(exc_info.exception.code, "context_limit_exceeded")
            self.assertEqual(exc_info.exception.status_code, 400)
            self.assertEqual(exc_info.exception.message, "This model's maximum context length is 20480 tokens.")
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)

    def test_non_streaming_preserves_the_context_error_code_for_context_rejections(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.base_url = "http://127.0.0.1/v1"
        runtime.timeout_s = 1.0
        runtime.api_key = None
        cases = (
            ("This model's maximum context length is 20480 tokens.", "context_limit_exceeded", 400),
            ("Unsupported setting.", "vllm_serve_invalid_request", 502),
        )
        for message, code, status in cases:
            with self.subTest(message=message):
                body = json.dumps({"error": {"message": message}}).encode("utf-8")
                error = HTTPError("http://127.0.0.1/v1/chat/completions", 400, "Bad Request", {}, BytesIO(body))
                with mock.patch.object(vllm_serve_module, "urlopen", side_effect=error):
                    with self.assertRaises(vllm_serve_module.BackendExecutionError) as raised:
                        engine.complete(ResponseRequest(model="gemma4", input="Hello"))
                self.assertEqual((raised.exception.code, raised.exception.status_code), (code, status))

    def test_upstream_error_message_fallbacks_and_size_limit(self) -> None:
        maximum = vllm_serve_module._MAX_UPSTREAM_ERROR_BYTES
        valid = b'{"error":{"message":"context length exceeded"}}'
        exact_limit = valid + (b" " * (maximum - len(valid)))
        cases = (
            ("empty", b"", None),
            ("invalid JSON", b"{", None),
            ("invalid UTF-8", b"\xff", None),
            ("non-object", b"[]", None),
            ("string error", b'{"error":"bad"}', None),
            ("empty message", b'{"error":{"message":""}}', None),
            ("exact limit", exact_limit, "context length exceeded"),
            ("over limit", exact_limit + b" ", None),
        )

        for label, body, expected in cases:
            with self.subTest(label=label):
                self.assertEqual(
                    vllm_serve_module.VllmServeEngine._upstream_error_message(body),
                    expected,
                )

    def test_rejects_max_num_seqs_in_extra_args(self) -> None:
        for extra_args in (
            ("--max-num-seqs", "8"),
            ("--max-num-seqs=8",),
            ("--max_num_seqs", "8"),
            ("--max_num_seqs=8",),
        ):
            with self.subTest(extra_args=extra_args):
                settings = ModelSettings(
                    model_path=None,
                    backend="vllm_serve",
                    vllm_model="/models/gemma4",
                    vllm_serve_extra_args=extra_args,
                )

                with self.assertRaisesRegex(ValueError, "controlled by target_inflight"):
                    vllm_serve_module.VllmServeEngine.__new__(
                        vllm_serve_module.VllmServeEngine
                    )._command(
                        settings=settings,
                        model_ref="/models/gemma4",
                        host="127.0.0.1",
                        port=18090,
                        remote_model="gemma4",
                    )

    def test_chat_completion_payload_uses_default_top_k(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults(top_k=11)
        request = ResponseRequest(model="gemma4", input="Hello")

        payload = engine._chat_completions_payload(
            runtime=mock.Mock(remote_model="gemma-local", config=ModelSettings(model_path=None)),
            request=request,
            decoding=engine._resolve_decoding(request.decoding),
        )

        self.assertEqual(payload["top_k"], 11)

    def test_gemma4_thinking_token_budget_is_forwarded(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        payload = engine._chat_completions_payload(
            runtime=mock.Mock(
                remote_model="gemma4",
                config=ModelSettings(
                    model_path=None,
                    backend="vllm_serve",
                    prompt_format="gemma4_template",
                ),
            ),
            request=ResponseRequest(
                model="gemma4",
                input="Write a story",
                thinking="enabled",
                thinking_token_budget=256,
            ),
            decoding=engine._resolve_decoding(DecodingParams(max_tokens=512)),
        )

        self.assertEqual(payload["thinking_token_budget"], 256)

    def test_mm_processor_kwargs_are_forwarded_only_when_requested(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="gemma4",
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="gemma4_template",
                vllm_mm_processor_kwargs=(("max_soft_tokens", 1120),),
            ),
        )

        requested = engine._chat_completions_payload(
            runtime=runtime,
            request=ResponseRequest(
                model="gemma4", input="Read this", mm_processor_kwargs={"max_soft_tokens": 560}
            ),
            decoding=engine._resolve_decoding(DecodingParams()),
        )
        default = engine._chat_completions_payload(
            runtime=runtime,
            request=ResponseRequest(model="gemma4", input="Read this"),
            decoding=engine._resolve_decoding(DecodingParams()),
        )

        self.assertEqual(requested["mm_processor_kwargs"], {"max_soft_tokens": 560})
        self.assertNotIn("mm_processor_kwargs", default)

    def test_mm_processor_kwargs_reach_vllm_over_http_streamed_or_not(self) -> None:
        bodies: list[dict[str, object]] = []
        message = {"id": "chat-1", "model": "gemma4", "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

        class ChatCompletionsHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                self.send_response(200)
                if body.get("stream"):
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunk = {
                        **message,
                        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                else:
                    reply = {
                        **message,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }],
                    }
                    data = json.dumps(reply).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, format, *args) -> None:
                del format, args

        server = ThreadingHTTPServer(("127.0.0.1", 0), ChatCompletionsHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.base_url = f"http://127.0.0.1:{server.server_port}/v1"
        runtime.timeout_s = 5.0
        runtime.api_key = None
        kwargs = {"max_soft_tokens": 560}
        try:
            completed = engine.complete(
                ResponseRequest(model="gemma4", input="Read this", mm_processor_kwargs=kwargs)
            )
            streamed = engine.stream(
                ResponseRequest(
                    model="gemma4", input="Read this", stream=True, mm_processor_kwargs=kwargs
                ),
                lambda event: True,
                CancellationToken(),
            )
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)

        self.assertEqual((completed.text, streamed.text), ("ok", "ok"))
        self.assertEqual([body.get("stream", False) for body in bodies], [False, True])
        self.assertEqual([body["mm_processor_kwargs"] for body in bodies], [kwargs, kwargs])

    def test_recommended_sampling_merges_per_request_without_leaking_defaults(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.config = ModelSettings(
            model_path=None, enable_thinking=True, reasoning_default="high",
            recommended_decoding={
                "default": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "repetition_penalty": 1.0},
                "off": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5},
                "high": {"temperature": 0.9},
            },
        )

        def payload(*, recommended=True, overrides=None, **controls):
            request = ResponseRequest(
                model="gemma4", input="Hello", **controls,
                decoding={"use_recommended": recommended, "max_tokens": 123, **(overrides or {})},
            )
            result = engine._chat_completions_payload(
                runtime=runtime, request=request, decoding=engine._resolve_decoding(request.decoding),
            )
            self.assertEqual(result["max_tokens"], 123)
            return {k: v for k, v in result.items() if k not in ("model", "messages", "max_tokens", "reasoning_effort")}

        base = {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "repetition_penalty": 1.0}
        off = {**base, "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
        self.assertEqual(payload(thinking="disabled"), off)
        self.assertEqual(payload(reasoning_effort="none"), off)
        explicit = {"temperature": 0.0, "presence_penalty": 0.0, "min_p": 0.1, "top_k": 9, "repetition_penalty": 1.1}
        self.assertEqual(payload(reasoning_effort="none", overrides=explicit), {**off, **explicit})
        self.assertEqual(payload(reasoning_effort="low"), base)
        self.assertEqual(payload(), {**base, "temperature": 0.9})
        self.assertEqual(payload(recommended=False), {"top_k": 1, "top_p": 1.0, "temperature": 0.1})
        runtime.config = ModelSettings(model_path=None)
        self.assertEqual(payload(), {})
        self.assertEqual(payload(overrides={"top_p": 0.5}), {"top_p": 0.5})

    def test_muse_and_nemotron_use_their_native_template_controls(self) -> None:
        from app.config import DEFAULT_SETTINGS_PATH, load_settings
        from app.engine.common import _model_thinking_modes

        engine = self._engine()
        profiles = load_settings(DEFAULT_SETTINGS_PATH).engine.models

        def payload(name, **options):
            request = ResponseRequest(model=name, input="Hello", **options)
            result = engine._chat_completions_payload(
                runtime=mock.Mock(remote_model=name, config=profiles[name]),
                request=request,
                decoding=engine._resolve_decoding(request.decoding),
            )
            self.assertNotIn("reasoning_effort", result)
            return result.get("chat_template_kwargs")

        muse = "muse-glimmer-30b-nvfp4-vllm-serve"
        nemotron = "nemotron-3.5-lightning-30b-a3b-nvfp4-vllm-serve"
        self.assertEqual(_model_thinking_modes("vllm_serve", profiles[muse].prompt_format), ["default"])
        self.assertEqual(profiles[muse].reasoning_efforts, ("low", "medium", "high", "xhigh"))
        self.assertIsNone(payload(muse))
        for effort in profiles[muse].reasoning_efforts:
            self.assertEqual(payload(muse, reasoning_effort=effort), {"reasoning_strength": effort})

        self.assertEqual(_model_thinking_modes("vllm_serve", profiles[nemotron].prompt_format),
                         ["default", "enabled", "disabled"])
        self.assertEqual(profiles[nemotron].reasoning_efforts, ())
        self.assertEqual(payload(nemotron), {"enable_thinking": True})
        self.assertEqual(payload(nemotron, thinking="enabled"), {"enable_thinking": True})
        self.assertEqual(payload(nemotron, thinking="disabled"), {"enable_thinking": False})

    def test_muse_glimmer_15_uses_native_effort_and_dflash(self) -> None:
        from app.config import DEFAULT_SETTINGS_PATH, load_settings

        name = "muse-glimmer-1.5-30b-nvfp4-vllm-serve"
        profile = load_settings(DEFAULT_SETTINGS_PATH).engine.models[name]
        self.assertEqual(profile.reasoning_efforts, ("low", "medium", "high", "xhigh"))
        self.assertEqual(profile.reasoning_default, "xhigh")
        self.assertEqual(profile.vllm_speculative_method, "dflash")
        self.assertEqual(profile.vllm_speculative_model, profile.vllm_model + "-assistant")
        self.assertEqual(profile.vllm_num_speculative_tokens, 15)

        engine = self._engine()
        for effort in profile.reasoning_efforts:
            request = ResponseRequest(model=name, input="Hello", reasoning_effort=effort)
            payload = engine._chat_completions_payload(
                runtime=mock.Mock(remote_model=name, config=profile),
                request=request,
                decoding=engine._resolve_decoding(request.decoding),
            )
            self.assertEqual(payload["reasoning_effort"], effort)
            self.assertNotIn("chat_template_kwargs", payload)

    def test_qwen_reasoning_effort_and_presence_penalty_are_opt_in(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="qwen4",
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="qwen3_template",
                reasoning_efforts=("none", "low", "high", "xhigh"),
            ),
        )
        for effort, penalty in ((None, None), ("none", 1.5), ("high", 0.0)):
            with self.subTest(effort=effort):
                request = ResponseRequest(
                    model="qwen4", input="Hello", reasoning_effort=effort,
                    decoding=DecodingParams(presence_penalty=penalty),
                )
                payload = engine._chat_completions_payload(
                    runtime=runtime, request=request,
                    decoding=engine._resolve_decoding(request.decoding),
                )
                self.assertNotIn("chat_template_kwargs", payload)
                if effort is None:
                    self.assertNotIn("reasoning_effort", payload)
                    self.assertNotIn("presence_penalty", payload)
                else:
                    self.assertEqual(payload["reasoning_effort"], effort)
                    self.assertEqual(payload["presence_penalty"], penalty)

    def test_skip_special_tokens_is_forwarded_only_when_given(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="mineru",
            config=ModelSettings(model_path=None, backend="vllm_serve", prompt_format="generic"),
        )
        for skip in (None, False, True):
            with self.subTest(skip=skip):
                request = ResponseRequest(
                    model="mineru", input="Hello",
                    decoding=DecodingParams(skip_special_tokens=skip),
                )
                payload = engine._chat_completions_payload(
                    runtime=runtime, request=request,
                    decoding=engine._resolve_decoding(request.decoding),
                )
                if skip is None:
                    self.assertNotIn("skip_special_tokens", payload)
                else:
                    self.assertIs(payload["skip_special_tokens"], skip)

    def test_gemma4_default_thinking_uses_model_configuration(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="gemma4",
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="gemma4_template",
                enable_thinking=False,
            ),
        )

        payload = engine._chat_completions_payload(
            runtime=runtime,
            request=ResponseRequest(model="gemma4", input="Hello"),
            decoding=engine._resolve_decoding(DecodingParams()),
        )

        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

    def test_gemma4_reasoning_effort_enables_thinking_and_accepts_partial_reasoning(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="gemma4",
            context_window=None,
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="gemma4_template",
                enable_thinking=False,
                reasoning_efforts=("none", "low"),
                thinking_token_budget_max=512,
            ),
        )
        engine._models = {"gemma4": runtime}
        upstream = {
            "choices": [{
                "finish_reason": "length",
                "message": {"content": None, "reasoning": "Still thinking."},
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 128},
        }

        with mock.patch.object(engine, "_post_json", return_value=upstream) as post:
            result = engine.complete(
                ResponseRequest(
                    model="gemma4",
                    input="Write a story",
                    reasoning_effort="low",
                    thinking_token_budget=128,
                )
            )

        self.assertEqual(post.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(post.call_args.args[1]["reasoning_effort"], "low")
        self.assertEqual(result.text, "")
        self.assertEqual(result.reasoning_text, "Still thinking.")

    def test_gemma4_thinking_uses_template_kwargs_and_exposes_reasoning(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        runtime = mock.Mock(
            remote_model="gemma4",
            context_window=None,
            config=ModelSettings(
                model_path=None,
                backend="vllm_serve",
                prompt_format="gemma4_template",
            ),
        )
        engine._models = {"gemma4": runtime}
        upstream = {
            "choices": [{"message": {"content": "391", "reasoning": "Calculate first."}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 7,
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        }
        with mock.patch.object(engine, "_post_json", return_value=upstream) as post:
            result = engine.complete(
                ResponseRequest(model="gemma4", input="17 * 23?", thinking="enabled")
            )

        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"],
            {"enable_thinking": True},
        )
        self.assertEqual(result.text, "391")
        self.assertEqual(result.reasoning_text, "Calculate first.")
        self.assertEqual(result.metrics.engine_reasoning_tokens, 4)

        with mock.patch.object(engine, "_post_json", return_value=upstream) as post:
            engine.complete(ResponseRequest(model="gemma4", input="17 * 23?", thinking="disabled"))
        self.assertEqual(
            post.call_args.args[1]["chat_template_kwargs"],
            {"enable_thinking": False},
        )

    def test_gemma4_keeps_reasoning_when_token_limit_prevents_final_answer(self) -> None:
        engine = vllm_serve_module.VllmServeEngine.__new__(
            vllm_serve_module.VllmServeEngine
        )
        engine.decoding_defaults = DecodingDefaults()
        engine._models = {
            "gemma4": mock.Mock(
                remote_model="gemma4",
                context_window=None,
                config=ModelSettings(
                    model_path=None,
                    backend="vllm_serve",
                    prompt_format="gemma4_template",
                ),
            )
        }
        upstream = {
            "choices": [{
                "finish_reason": "length",
                "message": {"content": None, "reasoning": "Still thinking."},
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 256},
        }
        with mock.patch.object(engine, "_post_json", return_value=upstream):
            result = engine.complete(
                ResponseRequest(model="gemma4", input="Write a story", thinking="enabled")
            )

        self.assertEqual(result.text, "")
        self.assertEqual(result.reasoning_text, "Still thinking.")
        self.assertEqual(result.metrics.engine_finish_reason, "length")

        with self.assertRaises(vllm_serve_module.BackendExecutionError):
            with mock.patch.object(engine, "_post_json", return_value=upstream):
                engine.complete(ResponseRequest(model="gemma4", input="Write a story"))

    def test_health_ignores_invalid_effective_context_limits(self) -> None:
        engine = self._engine()
        runtime = engine._models["gemma4"]
        runtime.health_url = "http://127.0.0.1:18090/v1/models"
        runtime.api_key = None
        for limit in (None, 0, True, "20480"):
            with self.subTest(limit=limit):
                response = FakeResponse({"data": [{"id": "gemma4", "max_model_len": limit}]})
                with mock.patch.object(vllm_serve_module, "urlopen", return_value=response):
                    engine._get_health(runtime)
                self.assertIsNone(runtime.context_window)

    def test_complete_distinguishes_unreported_cache_usage_from_zero(self) -> None:
        engine = self._engine()
        usage = {"prompt_tokens": 10, "completion_tokens": 1}
        request = ResponseRequest(model="gemma4", input="Hello")
        for reported in (None, 0):
            with self.subTest(reported=reported):
                upstream = {
                    "choices": [{"message": {"content": "Hi"}}],
                    "usage": usage if reported is None else {
                        **usage, "prompt_tokens_details": {"cached_tokens": reported},
                    },
                }
                with mock.patch.object(engine, "_post_json", return_value=upstream):
                    result = engine.complete(request)
                self.assertEqual(result.metrics.model_dump()["engine_cached_prompt_tokens"], reported)

    def test_starts_vllm_serve_and_posts_multimodal_chat_completion(self) -> None:
        settings = AppSettings(
            engine=EngineSettings(
                decoding=DecodingDefaults(
                    top_p=1.0,
                    temperature=0.1,
                    max_tokens=32,
                    stop=[],
                ),
                models={
                    "gemma4": ModelSettings(
                        model_path=None,
                        backend="vllm_serve",
                        target_inflight=7,
                        vllm_model="/models/nvidia/Gemma-4-26B-A4B-NVFP4",
                        vllm_dtype="auto",
                        vllm_gpu_memory_utilization=0.55,
                        vllm_kv_cache_memory_bytes=2147483648,
                        vllm_kv_cache_dtype="fp8",
                        vllm_max_model_len=8192,
                        vllm_tensor_parallel_size=1,
                        vllm_trust_remote_code=True,
                        vllm_enforce_eager=True,
                        vllm_limit_mm_per_prompt=(("image", 1), ("audio", 1)),
                        vllm_mm_processor_kwargs=(("max_soft_tokens", 560),),
                        vllm_speculative_method="mtp",
                        vllm_speculative_model="google/gemma-4-26B-A4B-it-assistant",
                        vllm_speculative_moe_backend="triton",
                        vllm_speculative_attention_backend="triton_attn",
                        vllm_num_speculative_tokens=4,
                        vllm_serve_binary="/opt/vllm/bin/vllm",
                        vllm_serve_host="127.0.0.1",
                        vllm_serve_port=18090,
                        vllm_serve_model_alias="gemma-local",
                        vllm_serve_timeout_s=12.5,
                        vllm_serve_start_timeout_s=1.0,
                        vllm_serve_stop_timeout_s=2.0,
                        vllm_serve_library_path=("/cuda/lib",),
                        vllm_serve_env=(("VLLM_USE_FLASHINFER_SAMPLER", "0"),),
                        vllm_serve_api_key="local-secret",
                        vllm_serve_extra_args=(
                            "--tool-call-parser",
                            "gemma4",
                            "--reasoning-parser",
                            "gemma4",
                            "--enable-auto-tool-choice",
                        ),
                    ),
                },
            ),
        )
        process = mock.Mock(pid=4321)
        process.poll.side_effect = [None, 0, 0]
        captured: dict[str, object] = {}

        def fake_popen(command, **kwargs):
            captured["command"] = list(command)
            captured["popen_kwargs"] = kwargs
            return process

        def fake_urlopen(request, *, timeout):
            if request.full_url == "http://127.0.0.1:18090/v1/models":
                captured["health_timeout"] = timeout
                return FakeResponse({"data": [
                    {"id": "other-model", "max_model_len": 4096},
                    {"id": "gemma-local", "max_model_len": 20480},
                ]})
            captured["chat_url"] = request.full_url
            captured["chat_headers"] = dict(request.header_items())
            captured["chat_timeout"] = timeout
            captured["chat_body"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse(
                {
                    "choices": [{"message": {"content": "  looks good  "}}],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 7},
                    },
                }
            )

        with (
            mock.patch.object(vllm_serve_module.subprocess, "Popen", side_effect=fake_popen),
            mock.patch.object(vllm_serve_module, "urlopen", side_effect=fake_urlopen),
            mock.patch.object(vllm_serve_module.os, "killpg", side_effect=[None, ProcessLookupError]) as killpg,
        ):
            engine = vllm_serve_module.VllmServeEngine(settings)
            result = engine.complete(
                ResponseRequest(
                    model="gemma4",
                    input=[
                        TextContent(text="Describe this."),
                        ImageContent(image_url=ImageUrlSpec(url="data:image/png;base64,abc")),
                        AudioContent(audio_url=AudioUrlSpec(url="data:audio/wav;base64,abc")),
                    ],
                    instructions="Be terse.",
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "result",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {"answer": {"type": "string"}},
                                "required": ["answer"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    decoding=DecodingParams(
                        top_k=7,
                        top_p=0.8,
                        temperature=0.2,
                        max_tokens=9,
                        stop=["DONE"],
                    ),
                )
            )
            engine._models["gemma4"].close()

        command = captured["command"]
        self.assertEqual(command[0], "/opt/vllm/bin/vllm")
        self.assertEqual(command[1], "serve")
        self.assertEqual(command[2], "/models/nvidia/Gemma-4-26B-A4B-NVFP4")
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--port") + 1], "18090")
        self.assertEqual(command[command.index("--served-model-name") + 1], "gemma-local")
        self.assertEqual(command[command.index("--dtype") + 1], "auto")
        self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "1")
        self.assertIn("--enable-prompt-tokens-details", command)
        self.assertEqual(command[command.index("--max-num-seqs") + 1], "7")
        self.assertEqual(command[command.index("--gpu-memory-utilization") + 1], "0.55")
        self.assertEqual(command[command.index("--kv-cache-memory-bytes") + 1], "2147483648")
        self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "fp8")
        self.assertEqual(command[command.index("--max-model-len") + 1], "8192")
        self.assertIn("--trust-remote-code", command)
        self.assertIn("--enforce-eager", command)
        self.assertEqual(
            json.loads(command[command.index("--limit-mm-per-prompt") + 1]),
            {"image": 1, "audio": 1},
        )
        self.assertEqual(
            json.loads(command[command.index("--mm-processor-kwargs") + 1]),
            {"max_soft_tokens": 560},
        )
        self.assertEqual(
            json.loads(command[command.index("--speculative-config") + 1]),
            {
                "method": "mtp",
                "num_speculative_tokens": 4,
                "model": "google/gemma-4-26B-A4B-it-assistant",
                "moe_backend": "triton",
                "attention_backend": "triton_attn",
            },
        )
        self.assertEqual(command[command.index("--api-key") + 1], "local-secret")
        self.assertIn("--tool-call-parser", command)
        self.assertIn("--reasoning-parser", command)
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertTrue(captured["popen_kwargs"]["start_new_session"])
        popen_env = captured["popen_kwargs"]["env"]
        self.assertTrue(popen_env["PATH"].startswith("/opt/vllm/bin"))
        self.assertTrue(popen_env["LD_LIBRARY_PATH"].startswith("/cuda/lib"))
        self.assertEqual(popen_env["VLLM_USE_FLASHINFER_SAMPLER"], "0")
        self.assertEqual(captured["chat_url"], "http://127.0.0.1:18090/v1/chat/completions")
        self.assertEqual(captured["chat_timeout"], 12.5)
        self.assertEqual(captured["health_timeout"], 1.0)
        self.assertEqual(captured["chat_headers"]["Authorization"], "Bearer local-secret")
        self.assertEqual(
            captured["chat_body"],
            {
                "model": "gemma-local",
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,abc",
                                    "detail": "auto",
                                },
                            },
                            {
                                "type": "audio_url",
                                "audio_url": {
                                    "url": "data:audio/wav;base64,abc",
                                },
                            },
                        ],
                    },
                ],
                "temperature": 0.2,
                "top_k": 7,
                "top_p": 0.8,
                "max_tokens": 9,
                "stop": ["DONE"],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "result",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                },
            },
        )
        self.assertEqual(result.text, "looks good")
        self.assertEqual(result.metrics.engine_prompt_tokens, 11)
        self.assertEqual(result.metrics.engine_output_tokens, 3)
        self.assertEqual(result.metrics.engine_context_window, 20480)
        self.assertEqual(result.metrics.engine_cached_prompt_tokens, 7)
        self.assertEqual(killpg.call_args_list, [mock.call(process.pid, signal.SIGTERM), mock.call(process.pid, 0)])

    def test_startup_failure_kills_remaining_workers_after_server_exit(self) -> None:
        engine = self._engine()
        settings = ModelSettings(
            model_path=None,
            backend="vllm_serve",
            vllm_model="/models/failing",
            vllm_serve_host="127.0.0.1",
            vllm_serve_port=18090,
            vllm_serve_stop_timeout_s=0.0,
        )
        process = mock.Mock(pid=4321)
        process.poll.return_value = 1
        with (
            mock.patch.object(engine, "_start_process", return_value=process),
            mock.patch.object(
                vllm_serve_module.os, "killpg", side_effect=[None, None, None, ProcessLookupError]
            ) as killpg,
            self.assertRaisesRegex(RuntimeError, "vllm serve exited during startup with code 1"),
        ):
            engine._build_runtime("failing", settings)

        self.assertEqual(killpg.call_args_list, [
            mock.call(process.pid, signal.SIGTERM),
            mock.call(process.pid, 0),
            mock.call(process.pid, signal.SIGKILL),
            mock.call(process.pid, 0),
        ])


if __name__ == "__main__":
    unittest.main()
