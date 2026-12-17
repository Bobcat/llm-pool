from __future__ import annotations

import importlib.util
import io
import json
import unittest
from unittest import mock
from urllib.error import HTTPError

HAS_PYDANTIC = importlib.util.find_spec("pydantic") is not None

if HAS_PYDANTIC:
    from app.config import AppSettings
    from app.config import DecodingDefaults
    from app.config import EngineSettings
    from app.config import ModelSettings
    import app.engine.anthropic_remote as anthropic_remote_module
    from app.engine.common import BackendExecutionError
    from app.engine.common import ResolvedDecoding
    from app.schemas import DecodingParams
    from app.schemas import Message
    from app.schemas import ResponseRequest
    from app.schemas import TextContent


class FakeResponse:
    def __init__(
        self,
        payload: dict[str, object],
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._payload = payload
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class RawFakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb

    def read(self) -> bytes:
        return self._payload


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class AnthropicRemoteEngineTests(unittest.TestCase):
    @staticmethod
    def _settings(**model_overrides) -> AppSettings:
        model_values = {
            "model_path": None,
            "backend": "anthropic_remote",
            "remote_api_kind": "messages",
            "remote_base_url": "https://api.anthropic.com/v1/",
            "remote_api_key_env": "ANTHROPIC_TEST_API_KEY",
            "remote_model": "claude-sonnet-5-5",
            "remote_timeout_s": 12.5,
            "remote_thinking": "disabled",
        }
        model_values.update(model_overrides)
        return AppSettings(
            engine=EngineSettings(
                decoding=DecodingDefaults(
                    top_k=40,
                    top_p=1.0,
                    temperature=0.1,
                    max_tokens=32,
                    stop=[],
                ),
                models={
                    "claude-test": ModelSettings(**model_values),
                },
            ),
        )

    def test_complete_posts_message_and_extracts_metrics(self) -> None:
        captured: dict[str, object] = {}

        def fake_urlopen(request, *, timeout):
            captured["url"] = request.full_url
            captured["headers"] = {
                name.lower(): value for name, value in request.header_items()
            }
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse(
                {
                    "id": "msg_123",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [
                        {"type": "thinking", "thinking": "internal"},
                        {"type": "text", "text": "  ver"},
                        {"type": "text", "text": "taling  "},
                    ],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 4,
                        "cache_creation_input_tokens": 6,
                        "cache_read_input_tokens": 10,
                        "output_tokens": 5,
                    },
                },
                headers={
                    "Request-Id": "req_123",
                    "Anthropic-Ratelimit-Requests-Limit": "50",
                    "Anthropic-Ratelimit-Requests-Remaining": "49",
                    "Set-Cookie": "must-not-leak",
                },
            )

        with mock.patch.dict(
            "os.environ",
            {"ANTHROPIC_TEST_API_KEY": "secret"},
            clear=False,
        ):
            with mock.patch.object(
                anthropic_remote_module,
                "urlopen",
                side_effect=fake_urlopen,
            ):
                engine = anthropic_remote_module.AnthropicRemoteEngine(
                    self._settings()
                )
                result = engine.complete(
                    ResponseRequest(
                        model="claude-test",
                        input="Hello",
                        instructions="Translate to Dutch.",
                        allow_remote=True,
                        thinking="disabled",
                        decoding=DecodingParams(
                            beam_size=2,
                            top_k=7,
                            top_p=0.8,
                            temperature=0.2,
                            repetition_penalty=1.1,
                            max_tokens=9,
                            stop=["DONE"],
                        ),
                    )
                )

        self.assertEqual(result.text, "vertaling")
        self.assertEqual(result.reasoning_text, "internal")
        self.assertEqual(result.metrics.engine_prompt_tokens, 20)
        self.assertEqual(result.metrics.engine_cached_prompt_tokens, 10)
        self.assertEqual(result.metrics.engine_output_tokens, 5)
        self.assertEqual(result.metrics.engine_finish_reason, "stop")
        self.assertIsNotNone(result.metrics.engine_tokens_per_second)
        self.assertEqual(captured["url"], "https://api.anthropic.com/v1/messages")
        self.assertEqual(captured["timeout"], 12.5)
        self.assertEqual(captured["headers"]["authorization"], "Bearer secret")
        self.assertEqual(captured["headers"]["anthropic-version"], "2026-10-21")
        self.assertEqual(
            captured["body"],
            {
                "model": "claude-sonnet-5-5",
                "system": "Translate to Dutch.",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 9,
                "stop_sequences": ["DONE"],
                "thinking": {"type": "between_tools"},
            },
        )
        metadata = result.metadata["upstream_response"]
        self.assertEqual(metadata["id"], "msg_123")
        self.assertNotIn("content", metadata)
        self.assertEqual(
            metadata["response_headers"],
            {
                "request-id": "req_123",
                "anthropic-ratelimit-requests-limit": "50",
                "anthropic-ratelimit-requests-remaining": "49",
            },
        )

    def test_payload_preserves_multi_turn_text_content(self) -> None:
        engine = anthropic_remote_module.AnthropicRemoteEngine.__new__(
            anthropic_remote_module.AnthropicRemoteEngine
        )
        runtime = anthropic_remote_module.AnthropicRemoteModelRuntime(
            config=ModelSettings(
                model_path=None,
                backend="anthropic_remote",
                remote_thinking="disabled",
            ),
            base_url="https://api.anthropic.com/v1",
            api_key_env="ANTHROPIC_TEST_API_KEY",
            remote_model="claude-sonnet-5-5",
            timeout_s=10.0,
        )
        payload = engine._messages_payload(
            runtime=runtime,
            request=ResponseRequest(
                model="claude-test",
                messages=[
                    Message(role="user", content="First"),
                    Message(role="assistant", content="Second"),
                    Message(
                        role="user",
                        content=[TextContent(text="Third")],
                    ),
                ],
                instructions="System",
            ),
            decoding=ResolvedDecoding(
                beam_size=1,
                top_k=20,
                top_p=0.9,
                temperature=0.0,
                repetition_penalty=1.0,
                max_tokens=100,
                stop=[],
            ),
        )

        self.assertEqual(
            payload["messages"],
            [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Third"}],
                },
            ],
        )
        self.assertEqual(payload["system"], "System")
        self.assertEqual(payload["thinking"], {"type": "between_tools"})

    def test_payload_has_no_system_without_instructions(self) -> None:
        engine = anthropic_remote_module.AnthropicRemoteEngine.__new__(
            anthropic_remote_module.AnthropicRemoteEngine
        )
        runtime = anthropic_remote_module.AnthropicRemoteModelRuntime(
            config=ModelSettings(model_path=None, backend="anthropic_remote", remote_thinking="disabled"),
            base_url="https://api.anthropic.com/v1",
            api_key_env="ANTHROPIC_TEST_API_KEY",
            remote_model="claude-sonnet-5-5",
            timeout_s=10.0,
        )
        decoding = ResolvedDecoding(
            beam_size=1, top_k=20, top_p=0.9, temperature=0.0, repetition_penalty=1.0, max_tokens=100, stop=[],
        )
        for instructions in (None, ""):
            payload = engine._messages_payload(
                runtime=runtime,
                request=ResponseRequest(model="claude-test", input="Hello", instructions=instructions),
                decoding=decoding,
            )
            self.assertNotIn("system", payload)

    def test_enabled_thinking_is_rejected(self) -> None:
        engine = anthropic_remote_module.AnthropicRemoteEngine.__new__(
            anthropic_remote_module.AnthropicRemoteEngine
        )
        runtime = anthropic_remote_module.AnthropicRemoteModelRuntime(
            config=ModelSettings(
                model_path=None,
                backend="anthropic_remote",
                remote_thinking=None,
            ),
            base_url="https://api.anthropic.com/v1",
            api_key_env="ANTHROPIC_TEST_API_KEY",
            remote_model="claude-sonnet-5-5",
            timeout_s=10.0,
        )
        with self.assertRaises(BackendExecutionError) as exc_info:
            engine._messages_payload(
                runtime=runtime,
                request=ResponseRequest(
                    model="claude-test",
                    input="Hello",
                    thinking="enabled",
                ),
                decoding=ResolvedDecoding(
                    beam_size=1,
                    top_k=20,
                    top_p=0.9,
                    temperature=0.0,
                    repetition_penalty=1.0,
                    max_tokens=100,
                    stop=[],
                ),
            )

        self.assertEqual(exc_info.exception.code, "thinking_unsupported")
        self.assertEqual(exc_info.exception.status_code, 400)

    def test_runtime_rejects_v1_features_outside_scope(self) -> None:
        invalid_settings = (
            ({"remote_api_kind": "chat_completions"}, "remote_api_kind"),
            ({"remote_max_retries": 1}, "remote_max_retries"),
            ({"remote_thinking": "enabled"}, "remote_thinking"),
            ({"reasoning_efforts": ("low",)}, "reasoning_efforts"),
            ({"modalities": ("text", "image")}, "modalities"),
            (
                {"remote_prompt_cache_key_enabled": True},
                "remote prompt caching",
            ),
            ({"remote_file_mode": "files_extract"}, "remote file input"),
        )
        with (
            mock.patch.dict(
                "os.environ",
                {"ANTHROPIC_TEST_API_KEY": "secret"},
                clear=False,
            ),
            mock.patch.object(anthropic_remote_module.LOGGER, "exception"),
        ):
            for overrides, expected in invalid_settings:
                with self.subTest(overrides=overrides):
                    with self.assertRaisesRegex(ValueError, expected):
                        anthropic_remote_module.AnthropicRemoteEngine(
                            self._settings(**overrides)
                        )

    def test_runtime_requires_the_supported_model_and_thinking_mode(self) -> None:
        for overrides, detail in (
            ({"remote_model": "claude-opus-5-5"}, "remote_model"),
            ({"remote_thinking": None}, "remote_thinking"),
        ):
            with self.subTest(overrides=overrides):
                with mock.patch.dict("os.environ", {"ANTHROPIC_TEST_API_KEY": "secret"}):
                    with self.assertRaisesRegex(ValueError, detail):
                        anthropic_remote_module.AnthropicRemoteEngine(self._settings(**overrides))

    def test_refusal_retains_finish_reason_and_provider_details(self) -> None:
        details = {"category": "safety", "explanation": "Request declined."}
        refusal = FakeResponse({"content": [], "stop_reason": "refusal", "stop_details": details})
        with mock.patch.dict("os.environ", {"ANTHROPIC_TEST_API_KEY": "secret"}):
            with mock.patch.object(anthropic_remote_module, "urlopen", return_value=refusal):
                engine = anthropic_remote_module.AnthropicRemoteEngine(self._settings())
                result = engine.complete(ResponseRequest(
                    model="claude-test", input="Example", allow_remote=True,
                ))

        self.assertEqual(result.text, "")
        self.assertEqual(result.metrics.engine_finish_reason, "refusal")
        self.assertEqual(result.metadata["upstream_response"]["stop_details"], details)

    def test_invalid_json_is_a_parse_failure(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"ANTHROPIC_TEST_API_KEY": "secret"},
            clear=False,
        ):
            with mock.patch.object(
                anthropic_remote_module,
                "urlopen",
                return_value=RawFakeResponse(b"not json"),
            ):
                engine = anthropic_remote_module.AnthropicRemoteEngine(
                    self._settings()
                )
                with self.assertRaises(BackendExecutionError) as exc_info:
                    engine.complete(
                        ResponseRequest(model="claude-test", input="Hello")
                    )

        self.assertEqual(exc_info.exception.code, "upstream_response_parse_failure")
        self.assertEqual(exc_info.exception.status_code, 502)

    def test_http_rate_limit_includes_upstream_detail_and_retry_after(self) -> None:
        error = HTTPError(
            "https://api.anthropic.com/v1/messages",
            429,
            "Too Many Requests",
            {"retry-after": "7"},
            io.BytesIO(
                json.dumps(
                    {
                        "error": {
                            "type": "rate_limit_error",
                            "message": "Too many requests",
                        }
                    }
                ).encode("utf-8")
            ),
        )
        engine = anthropic_remote_module.AnthropicRemoteEngine.__new__(
            anthropic_remote_module.AnthropicRemoteEngine
        )

        mapped = engine._map_http_error(error)

        self.assertEqual(mapped.code, "upstream_rate_limit")
        self.assertEqual(mapped.status_code, 429)
        self.assertIn("Too many requests", mapped.message)
        self.assertIn("retry after 7s", mapped.message)

    def test_finish_reason_is_normalized(self) -> None:
        expected = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "max_tokens": "length",
            "model_context_window_exceeded": "length",
            "refusal": "refusal",
            "pause_turn": "pause_turn",
        }
        for upstream, normalized in expected.items():
            with self.subTest(upstream=upstream):
                self.assertEqual(
                    anthropic_remote_module.AnthropicRemoteEngine._finish_reason(
                        {"stop_reason": upstream}
                    ),
                    normalized,
                )


if __name__ == "__main__":
    unittest.main()
