from __future__ import annotations

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from io import BytesIO
import json
import os
import ssl
import threading
import unittest
from unittest import mock

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

if HAS_PYDANTIC:
    from app.config import AppSettings, EngineSettings, ModelSettings
    from app.engine.common import BackendExecutionError
    from app.engine.openai_remote import OpenAIRemoteEngine
    from app.engine.scheduler import CancellationToken
    from app.schemas import ResponseRequest


def sse(*chunks) -> bytes:
    return b"".join(
        b"data: " + (chunk if isinstance(chunk, bytes) else json.dumps(chunk).encode()) + b"\r\n\r\n"
        for chunk in chunks
    )


def choice(finish=None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@contextmanager
def provider(serve):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            serve(self, body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join(timeout=2)


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class RemoteStreamingTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"STREAM_TEST_KEY": "fixture", "no_proxy": "127.0.0.1,example.test"})
        env.start()
        self.addCleanup(env.stop)
        self.request = ResponseRequest(model="chat", input="Hello", allow_remote=True, stream=True)

    def engine(self, base_url="https://example.test/v1", **overrides):
        profile = ModelSettings(
            model_path=None, backend="openai_remote", remote_api_kind="chat_completions",
            remote_base_url=base_url, remote_model="test", remote_api_key_env="STREAM_TEST_KEY",
            remote_tool_calling=True, remote_thinking="enabled", context_limit_tokens=8192,
            remote_timeout_s=4, **overrides,
        )
        return OpenAIRemoteEngine(AppSettings(engine=EngineSettings(models={"chat": profile})))

    def test_remote_provider_never_receives_or_supplies_a_rendered_prompt(self):
        observed = []

        def serve(handler, body):
            observed.append(body)
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(sse({**choice("stop", content="OK"), "prompt_text": "private"}, b"[DONE]"))

        with provider(serve) as url:
            engine = self.engine(url)
            for enabled in (False, True):
                request = self.request.model_copy(update={"return_prompt_text": enabled})
                result = engine.stream(request, lambda event: True, CancellationToken())
                self.assertEqual(result.text, "OK")
                self.assertNotIn("prompt_text", result.metadata)
                self.assertNotIn("prompt_text", result.metadata["upstream_response"])
        self.assertEqual(observed[0], observed[1])
        self.assertNotIn("return_prompt_text", observed[1])

    def test_tool_choice_none_keeps_remote_definitions_and_reasoning(self):
        requests = []

        def serve(handler, body):
            requests.append(body)
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(sse(choice("stop", content="OK"), b"[DONE]"))

        with provider(serve) as url:
            engine = self.engine(url)
            for mode in ("auto", "none"):
                request = ResponseRequest(
                    model="chat", allow_remote=True, stream=True, tool_choice=mode,
                    tools=[{"function": {"name": "find", "description": "Find", "parameters": {}}}],
                    messages=[{"role": "user", "content": "Search"},
                              {"role": "assistant", "reasoning_content": "Check", "content": "Searching",
                               "tool_calls": [{"id": "a", "function": {"name": "find", "arguments": "{}"}}]},
                              {"role": "tool", "tool_call_id": "a", "content": "OK"}],
                )
                engine.stream(request, lambda event: True, CancellationToken())
        auto, closed = requests
        self.assertNotIn("tool_choice", auto)
        self.assertEqual(closed, {**auto, "tool_choice": "none"})
        self.assertEqual(closed["tools"][0]["function"]["name"], "find")
        self.assertEqual(closed["messages"][-2]["reasoning_content"], "Check")

    def test_receives_reasoning_and_text_before_provider_can_finish(self):
        observed = {}
        events = []
        first_text = threading.Event()

        def serve(handler, body):
            observed.update(path=handler.path, headers=handler.headers, body=body)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.end_headers()
            handler.wfile.write(b": keep-alive\r\n\r\n" + sse(
                choice(role="assistant", content=None),
                choice(reasoning_content="checking"),
                choice(content="  one "),
            ))
            observed["live"] = first_text.wait(timeout=2)
            handler.wfile.write(sse(
                choice(content="\n"),
                choice("stop", content="two  "),
                {"choices": [], "usage": {
                    "prompt_tokens": 15, "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 5},
                    "completion_tokens_details": {"reasoning_tokens": 2},
                }},
                b"[DONE]",
            ))

        def emit(event):
            events.append((event.type, event.delta))
            if event.type == "output_text.delta":
                first_text.set()
            return True

        with provider(serve) as url:
            result = self.engine(url).stream(self.request, emit, CancellationToken())
        self.assertTrue(observed["live"])
        self.assertEqual(observed["path"], "/v1/chat/completions")
        self.assertEqual(observed["headers"]["Authorization"], "Bearer fixture")
        self.assertEqual(observed["headers"]["Accept"], "text/event-stream")
        self.assertTrue(observed["body"]["stream"])
        self.assertEqual(observed["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(events, [
            ("reasoning_text.delta", "checking"), ("output_text.delta", "one"), ("output_text.delta", " \ntwo"),
        ])
        self.assertEqual(result.text, "one \ntwo")
        self.assertEqual(result.reasoning_text, "checking")
        self.assertEqual(result.metrics.engine_prompt_tokens, 15)
        self.assertEqual(result.metrics.engine_output_tokens, 7)
        self.assertEqual(result.metrics.engine_cached_prompt_tokens, 5)
        self.assertEqual(result.metrics.engine_reasoning_tokens, 2)
        self.assertEqual(result.metrics.engine_context_window, 8192)
        self.assertEqual(result.metadata["upstream_response"]["choices"], [{"index": 0, "finish_reason": "stop"}])
        self.assertNotIn("checking", str(result.metadata))

    def test_cancel_interrupts_headers_and_blocked_body(self):
        for headers in (False, True):
            with self.subTest(headers=headers):
                waiting = threading.Event()
                closed = threading.Event()
                token = CancellationToken()
                results = []

                def serve(handler, body):
                    if headers:
                        handler.send_response(200)
                        handler.send_header("Content-Type", "text/event-stream")
                        handler.end_headers()
                        handler.wfile.write(sse(choice(content="partial")))
                    else:
                        waiting.set()
                    handler.connection.settimeout(3)
                    if handler.connection.recv(1) == b"":
                        closed.set()

                def emit(event):
                    waiting.set()
                    return True

                with provider(serve) as url:
                    engine = self.engine(url)
                    worker = threading.Thread(target=lambda: results.append(engine.stream(self.request, emit, token)))
                    worker.start()
                    try:
                        self.assertTrue(waiting.wait(timeout=2))
                    finally:
                        token.cancel()
                        worker.join(timeout=2)
                    self.assertFalse(worker.is_alive())
                    self.assertTrue(closed.wait(timeout=1))
                    self.assertEqual(results[0].metrics.engine_finish_reason, "cancelled")
                    self.assertEqual(results[0].text, "partial" if headers else "")
                    self.assertFalse(results[0].tool_calls)

    def test_https_uses_verified_transport_and_handles_interleaved_tool_fragments(self):
        request = ResponseRequest(
            model="chat", input="Search", allow_remote=True, stream=True,
            tools=[{"function": {"name": "find", "description": "Find", "parameters": {}}}],
        )
        chunks = sse(
            choice(tool_calls=[
                {"index": 1, "id": "b", "type": "function", "function": {"name": "fi", "arguments": '{"b":'}},
                {"index": 0, "id": "a", "function": {"name": "find", "arguments": "{"}},
            ]),
            choice(tool_calls=[
                {"index": 0, "function": {"arguments": "}"}},
                {"index": 1, "function": {"name": "nd", "arguments": "2}"}},
            ]),
            {**choice("tool_calls"), "usage": {"prompt_tokens": 12, "prompt_cache_hit_tokens": 6}},
            b"[DONE]",
        )
        with mock.patch("app.engine.chat_stream.HTTPSConnection", autospec=True) as tls:
            response = BytesIO(chunks)
            response.status = 200
            connection = tls.return_value
            connection.sock = mock.Mock()
            connection.getresponse.return_value = response
            result = self.engine().stream(request, lambda e: self.fail("unexpected text"), CancellationToken())
        tls.assert_called_once_with("example.test", None, timeout=4)
        self.assertEqual(result.metrics.engine_cached_prompt_tokens, 6)
        self.assertEqual(result.metrics.engine_finish_reason, "tool_calls")
        self.assertEqual([(c.id, c.function.name, c.function.arguments) for c in result.tool_calls],
                         [("a", "find", "{}"), ("b", "find", '{"b":2}')])

    def test_rejects_broken_streams_without_retry_or_partial_tool_calls(self):
        request = ResponseRequest(
            model="chat", input="Search", allow_remote=True, stream=True,
            tools=[{"function": {"name": "find", "description": "Find", "parameters": {}}}],
        )
        engine = self.engine()
        call = {"index": 0, "id": "a", "function": {"name": "find", "arguments": "{}"}}
        cases = [
            (choice("stop", content="partial"),),
            (choice(content="partial"), b"[DONE]"),
            (choice("tool_calls", tool_calls=[call]),),
            (choice("tool_calls", tool_calls=[{**call, "function": {"name": "find"}}]), b"[DONE]"),
            (choice("tool_calls", tool_calls=[call, {**call, "index": 1}]), b"[DONE]"),
            (choice(tool_calls=[call]), choice("tool_calls", tool_calls=[{"index": 0, "id": "b"}]), b"[DONE]"),
            (b"{", b"[DONE]"),
            (b"\xff", b"[DONE]"),
            (choice(content="partial"), {"error": {"message": "private provider data"}}, b"[DONE]"),
        ]
        for chunks in cases:
            with self.subTest(chunks=chunks), mock.patch.object(
                engine, "_open_stream", return_value=BytesIO(sse(*chunks)),
            ) as upstream, self.assertRaises(BackendExecutionError) as error:
                engine.stream(request, lambda e: True, CancellationToken())
            self.assertIn(error.exception.code, {"upstream_server_error", "upstream_response_parse_failure"})
            self.assertNotIn("private provider data", error.exception.message)
            upstream.assert_called_once()

    def test_tool_fragments_require_a_tool_finish_unless_output_was_truncated(self):
        request = ResponseRequest(
            model="chat", input="Search", allow_remote=True, stream=True,
            tools=[{"function": {"name": "find", "description": "Find", "parameters": {}}}],
        )
        engine = self.engine()
        call = {"index": 0, "id": "a", "function": {"name": "find", "arguments": "{}"}}
        start = choice(tool_calls=[call])
        with (
            mock.patch.object(engine, "_open_stream", return_value=BytesIO(sse(start, choice("stop"), b"[DONE]"))),
            self.assertRaises(BackendExecutionError) as error,
        ):
            engine.stream(request, lambda e: True, CancellationToken())
        self.assertEqual(error.exception.code, "upstream_response_parse_failure")

        partial = choice(tool_calls=[{**call, "function": {"name": "find", "arguments": "{"}}])
        truncated = sse(choice(content="Searching"), partial, choice("length"), b"[DONE]")
        with mock.patch.object(engine, "_open_stream", return_value=BytesIO(truncated)):
            result = engine.stream(request, lambda e: True, CancellationToken())
        self.assertEqual(result.metrics.engine_finish_reason, "length")
        self.assertEqual(result.text, "Searching")
        self.assertFalse(result.tool_calls)

    def test_certificate_failure_is_a_connection_error_before_sending(self):
        with mock.patch("app.engine.chat_stream.HTTPSConnection", autospec=True) as tls:
            connection = tls.return_value
            connection.connect.side_effect = ssl.SSLCertVerificationError("untrusted certificate")
            with self.assertRaises(BackendExecutionError) as error:
                self.engine().stream(self.request, lambda e: True, CancellationToken())
        self.assertEqual(error.exception.code, "upstream_connection_error")
        connection.request.assert_not_called()
        connection.close.assert_called_once()

    def test_rate_limit_has_the_same_error_code_as_json(self):
        def serve(handler, body):
            handler.send_response(429)
            handler.end_headers()
            handler.wfile.write(b'{"error":{"message":"slow down"}}')

        with provider(serve) as url, self.assertRaises(BackendExecutionError) as error:
            self.engine(url).stream(self.request, lambda event: True, CancellationToken())
        self.assertEqual(error.exception.code, "upstream_rate_limit")
        self.assertNotIn("slow down", error.exception.message)

    def test_does_not_bypass_a_configured_provider_proxy(self):
        with (
            mock.patch.dict(os.environ, {"https_proxy": "http://proxy.test", "no_proxy": "localhost"}),
            mock.patch("app.engine.chat_stream.HTTPSConnection") as direct,
            self.assertRaises(BackendExecutionError) as error,
        ):
            self.engine().stream(self.request, lambda event: True, CancellationToken())
        self.assertEqual(error.exception.code, "upstream_proxy_unsupported")
        direct.assert_not_called()

    def test_cancel_during_file_upload_still_deletes_the_file_and_skips_completion(self):
        engine = self.engine(remote_file_mode="files_extract", remote_file_purpose="file-extract")
        token = CancellationToken()
        file = {"type": "file", "file": {"filename": "test.txt", "file_data": "data:text/plain;base64,YQ=="}}
        request = ResponseRequest(model="chat", input=[file, file], stream=True, allow_remote=True)

        def upload(*args, **kwargs):
            token.cancel()
            return "file-1"

        with (
            mock.patch.object(engine, "_upload_file", side_effect=upload) as sent,
            mock.patch.object(engine, "_get_file_content") as read,
            mock.patch.object(engine, "_delete_file_best_effort") as delete,
            mock.patch("app.engine.chat_stream.HTTPSConnection") as connect,
        ):
            result = engine.stream(request, lambda event: True, token)
        self.assertEqual(result.metrics.engine_finish_reason, "cancelled")
        sent.assert_called_once()
        read.assert_not_called()
        delete.assert_called_once_with(engine._models["chat"], "file-1")
        connect.assert_not_called()
