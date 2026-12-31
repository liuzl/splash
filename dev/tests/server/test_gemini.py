"""Unit tests for Splash's Google Gemini v1beta dialect."""

from __future__ import annotations

import unittest
from email.message import Message
from types import SimpleNamespace

from server import http_security, server
from server.dialects import gemini
from server.errors import APIError


def _headers(**pairs):
    msg = Message()
    for key, value in pairs.items():
        msg[key] = value
    return msg


class TestGeminiDialect(unittest.TestCase):
    def test_routes_and_error_dialect(self):
        route, cap = server.find_route(
            "/v1beta/models/qwen4-35b-a3b:streamGenerateContent", "POST"
        )
        self.assertIsNotNone(route)
        self.assertEqual(cap, ("qwen4-35b-a3b", "streamGenerateContent"))
        self.assertIs(route.errors, gemini.ERRORS)

        route, cap = server.find_route(
            "/v1beta/models/gemini-4-hydrogen:generateContent", "POST"
        )
        self.assertIsNotNone(route)
        self.assertEqual(cap, ("gemini-4-hydrogen", "generateContent"))

        route, cap = server.find_route(
            "/v1beta/models/gemini-4-hydrogen:countTokens", "POST"
        )
        self.assertIsNotNone(route)
        self.assertEqual(cap, ("gemini-4-hydrogen",))

        self.assertIsNone(
            server.find_route("/v1beta/models/gemini-4:interactions", "POST")[0]
        )
        self.assertIsNone(
            server.find_route("/v1beta/models/a/b:generateContent", "POST")[0]
        )
        self.assertIs(
            server.path_errors("/v1beta/models/unknown:badMethod"), gemini.ERRORS
        )

    def test_query_key_rejected(self):
        with self.assertRaises(APIError) as ctx:
            gemini._reject_query_key("/v1beta/models/g:generateContent?key=secret")
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(APIError):
            gemini._reject_query_key("/v1beta/models/g:generateContent?alt=sse&API_KEY=x")
        gemini._reject_query_key("/v1beta/models/g:streamGenerateContent?alt=sse")

    def test_x_goog_api_key_auth(self):
        http_security.authenticate(_headers(**{"X-Goog-Api-Key": "k"}), "k")
        with self.assertRaises(APIError) as ctx:
            http_security.authenticate(_headers(**{"X-Goog-Api-Key": "wrong"}), "k")
        self.assertEqual(ctx.exception.status, 401)
        dup = Message()
        dup.add_header("X-Goog-Api-Key", "k")
        dup.add_header("X-Goog-Api-Key", "k")
        with self.assertRaises(APIError):
            http_security.authenticate(dup, "k")

    def test_schema_normalization_and_tool_precedence(self):
        body = {
            "contents": [{"role": "user", "parts": [{"text": "Lookup 42"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "lookup_item",
                            "description": "Lookup synthetic item",
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {
                                    "id": {"type": "INTEGER"},
                                    "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
                                },
                                "required": ["id"],
                            },
                        },
                        {
                            "name": "read_demo",
                            "parametersJsonSchema": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                            },
                            "parameters": {"type": "OBJECT"},
                        },
                    ]
                }
            ],
        }
        chat = gemini.to_chat_body(body)
        p0 = chat["tools"][0]["function"]["parameters"]
        self.assertEqual(p0["type"], "object")
        self.assertEqual(p0["properties"]["id"]["type"], "integer")
        self.assertEqual(p0["properties"]["tags"]["type"], "array")
        self.assertEqual(p0["properties"]["tags"]["items"]["type"], "string")
        p1 = chat["tools"][1]["function"]["parameters"]
        self.assertIn("path", p1["properties"])

    def test_model_role_function_response_and_thought_replay(self):
        body = {
            "contents": [
                {"role": "user", "parts": [{"text": "Check alpha"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "thought": True,
                            "text": "Plan step 1",
                            "thoughtSignature": "opaque-sig",
                        },
                        {
                            "functionCall": {
                                "id": "call_7",
                                "name": "run_command",
                                "args": {"CommandLine": "echo OK"},
                            }
                        },
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "call_7",
                                "name": "run_command",
                                "response": {"output": "OK"},
                            }
                        }
                    ],
                },
            ]
        }
        chat = gemini.to_chat_body(body)
        self.assertEqual([m["role"] for m in chat["messages"]], ["user", "assistant", "tool"])
        self.assertEqual(chat["messages"][1]["reasoning_content"], "Plan step 1")
        self.assertEqual(chat["messages"][2]["tool_call_id"], "call_7")
        self.assertIn("OK", chat["messages"][2]["content"])

    def test_fifo_mixed_turn_missing_and_legacy_role(self):
        body = {
            "contents": [
                {"parts": [{"text": "Start"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "ping", "args": {"t": "a"}}},
                        {"functionCall": {"name": "ping", "args": {"t": "b"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {"text": "User note"},
                        {"functionResponse": {"name": "ping", "response": {"t": "a"}}},
                        {"functionResponse": {"name": "ping", "response": {"t": "b"}}},
                    ],
                },
                {
                    "role": "function",
                    "parts": [
                        {"functionResponse": {"name": "ping", "response": {"t": "c"}}}
                    ],
                },
            ]
        }
        chat = gemini.to_chat_body(body)
        self.assertEqual(
            [m["role"] for m in chat["messages"]],
            ["user", "assistant", "tool", "tool", "user", "tool"],
        )
        tc1 = chat["messages"][1]["tool_calls"][0]["id"]
        tc2 = chat["messages"][1]["tool_calls"][1]["id"]
        self.assertEqual(chat["messages"][2]["tool_call_id"], tc1)
        self.assertEqual(chat["messages"][3]["tool_call_id"], tc2)
        self.assertEqual(chat["messages"][4]["content"], "User note")

    def test_generation_config_and_errors(self):
        chat = gemini.to_chat_body(
            {
                "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
                "generationConfig": {
                    "maxOutputTokens": 64,
                    "temperature": 0,
                    "topP": 0.9,
                    "presencePenalty": 0.5,
                    "thinkingConfig": {"thinkingBudget": 0},
                    "responseMimeType": "application/json",
                },
            }
        )
        self.assertEqual(chat["max_completion_tokens"], 64)
        self.assertEqual(chat["temperature"], 0.0)
        self.assertEqual(chat["top_p"], 0.9)
        self.assertEqual(chat["presence_penalty"], 0.5)
        self.assertEqual(chat["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(chat["response_format"], {"type": "json_object"})

        chat_tb = gemini.to_chat_body(
            {
                "contents": [{"role": "user", "parts": [{"text": "Think"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 128}},
            }
        )
        self.assertEqual(chat_tb["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(chat_tb["thinking_token_budget"], 128)

        chat_lvl = gemini.to_chat_body(
            {
                "contents": [{"role": "user", "parts": [{"text": "Think"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingLevel": "MEDIUM"}},
            }
        )
        self.assertEqual(chat_lvl["chat_template_kwargs"], {"enable_thinking": True})

        with self.assertRaises(APIError):
            gemini.to_chat_body(
                {
                    "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
                    "generationConfig": {"temperature": 2.5},
                }
            )

        with self.assertRaises(APIError):
            gemini.to_chat_body({"contents": []})
        with self.assertRaises(APIError):
            gemini.to_chat_body(
                {
                    "contents": [
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "application/x-unknown",
                                        "data": "AAAA",
                                    }
                                }
                            ],
                        }
                    ]
                }
            )

    def test_response_usage_no_double_count(self):
        result = SimpleNamespace(
            reason="stop",
            prompt_tokens=100,
            completion_tokens=30,
            cache=SimpleNamespace(matched_tokens=20),
        )
        job = SimpleNamespace(reasoning_tokens=10)
        collected = SimpleNamespace(
            result=result,
            reasoning="thinking",
            content="done",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "ping", "arguments": '{"host":"a"}'},
                }
            ],
        )
        body = gemini.response_body(collected, job)
        cand = body["candidates"][0]
        self.assertEqual(cand["finishReason"], "STOP")
        self.assertEqual(cand["content"]["parts"][0], {"thought": True, "text": "thinking"})
        self.assertEqual(cand["content"]["parts"][2]["functionCall"]["args"], {"host": "a"})
        usage = body["usageMetadata"]
        self.assertEqual(usage["promptTokenCount"], 100)
        self.assertEqual(usage["candidatesTokenCount"], 20)
        self.assertEqual(usage["thoughtsTokenCount"], 10)
        self.assertEqual(usage["cachedContentTokenCount"], 20)
        self.assertEqual(usage["totalTokenCount"], 130)

        err_payload = gemini.ERRORS.payload(APIError(400, "bad input"))
        self.assertEqual(
            err_payload,
            {"error": {"code": 400, "message": "bad input", "status": "INVALID_ARGUMENT"}},
        )

    def test_stream_emits_thought_text_and_final_function_call(self):
        events = []
        started = []
        result = SimpleNamespace(
            reason="stop",
            prompt_tokens=20,
            completion_tokens=10,
            cache=SimpleNamespace(matched_tokens=5),
        )
        collected = SimpleNamespace(
            result=result,
            reasoning="Let me check.",
            content="Done.",
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_demo", "arguments": '{"path":"/tmp/a"}'},
                }
            ],
        )

        class FakeExchange:
            def start_event_stream(self):
                started.append(True)

            def sse(self, payload):
                events.append(payload)

            def sse_keepalive(self):
                pass

            def collect(self, _job, *, on_start, streaming, on_text, on_tool_delta, on_idle):
                self.assert_true = streaming
                on_start()
                on_text("reasoning_content", "Let me check.")
                on_text("content", "Done.")
                on_tool_delta({})
                return collected

            def guarded_stream(self, _job, run, _send_error):
                run()

        gemini.stream(FakeExchange(), SimpleNamespace(reasoning_tokens=4))
        self.assertEqual(started, [True])
        self.assertEqual(len(events), 3)
        self.assertEqual(
            events[0]["candidates"][0]["content"]["parts"],
            [{"thought": True, "text": "Let me check."}],
        )
        self.assertEqual(
            events[1]["candidates"][0]["content"]["parts"],
            [{"text": "Done."}],
        )
        self.assertEqual(
            events[2]["candidates"][0]["content"]["parts"][0]["functionCall"],
            {"id": "call_2", "name": "read_demo", "args": {"path": "/tmp/a"}},
        )
        self.assertEqual(events[2]["candidates"][0]["finishReason"], "STOP")
        self.assertEqual(
            events[2]["usageMetadata"],
            {
                "promptTokenCount": 20,
                "candidatesTokenCount": 6,
                "thoughtsTokenCount": 4,
                "cachedContentTokenCount": 5,
                "totalTokenCount": 30,
            },
        )


if __name__ == "__main__":
    unittest.main()
