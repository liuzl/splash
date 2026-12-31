"""Google Gemini v1beta stateless API: generateContent, streamGenerateContent, countTokens."""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from functools import partial
from urllib.parse import parse_qsl, urlsplit

from .. import json_codec, request_fields
from ..chat_messages import media_content, media_part
from ..errors import APIError, ErrorDialect, oldest_image_named

GENERATE_PATH = re.compile(
    r"/v1beta/models/([^/:]+):(generateContent|streamGenerateContent)"
)
COUNT_TOKENS_PATH = re.compile(r"/v1beta/models/([^/:]+):countTokens")

_TYPE_MAP = {
    "OBJECT": "object",
    "STRING": "string",
    "ARRAY": "array",
    "INTEGER": "integer",
    "NUMBER": "number",
    "BOOLEAN": "boolean",
    "NULL": "null",
}

_ALLOWED_IMAGE_MIMES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
        "image/gif",
        "image/bmp",
    }
)


def _reject_query_key(path: str) -> None:
    """Reject API keys passed in query parameters to prevent leakage in access logs."""
    query = urlsplit(path).query
    if not query:
        return
    for name, _ in parse_qsl(query, keep_blank_values=True):
        if name.lower() in ("key", "api_key"):
            raise APIError(
                400,
                "API keys in query parameters are rejected; use X-Goog-Api-Key header",
            )


def normalize_schema(schema):
    """Recursively lowercase Gemini OpenAPI-style uppercase JSON Schema types."""
    if isinstance(schema, list):
        return [normalize_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "type":
            if isinstance(value, str):
                out[key] = _TYPE_MAP.get(value, value)
            elif isinstance(value, list):
                out[key] = [
                    _TYPE_MAP.get(v, v) if isinstance(v, str) else v for v in value
                ]
            else:
                out[key] = value
        elif key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {k: normalize_schema(v) for k, v in value.items()}
        elif key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf"):
            out[key] = normalize_schema(value)
        else:
            out[key] = value
    return out


def _parse_tools(body: dict) -> tuple[list[dict], str | dict | None]:
    raw_tools = body.get("tools")
    if raw_tools is None:
        return [], None
    if not isinstance(raw_tools, list):
        raise APIError(400, "'tools' must be an array")
    tools: list[dict] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            raise APIError(400, "Each entry in 'tools' must be an object")
        decls = entry.get("functionDeclarations")
        if decls is None:
            continue
        if not isinstance(decls, list):
            raise APIError(400, "'tools[].functionDeclarations' must be an array")
        for decl in decls:
            if not isinstance(decl, dict):
                raise APIError(400, "Each entry in 'functionDeclarations' must be an object")
            name = decl.get("name")
            if not isinstance(name, str) or not name:
                raise APIError(400, "Each functionDeclaration requires a non-empty string 'name'")
            fn: dict = {"name": name}
            desc = decl.get("description")
            if isinstance(desc, str):
                fn["description"] = desc
            schema = decl.get("parametersJsonSchema")
            if schema is None:
                schema = decl.get("parameters")
            if isinstance(schema, dict):
                fn["parameters"] = normalize_schema(schema)
            else:
                fn["parameters"] = {"type": "object"}
            tools.append({"type": "function", "function": fn})

    tool_choice: str | dict | None = None
    tc = body.get("toolConfig")
    if isinstance(tc, dict):
        fcc = tc.get("functionCallingConfig")
        if isinstance(fcc, dict):
            mode = fcc.get("mode")
            if mode == "NONE":
                tool_choice = "none"
            elif mode == "ANY" and tools:
                allowed = fcc.get("allowedFunctionNames")
                if (
                    isinstance(allowed, list)
                    and len(allowed) == 1
                    and isinstance(allowed[0], str)
                    and allowed[0]
                ):
                    tool_choice = {"type": "function", "function": {"name": allowed[0]}}
                else:
                    tool_choice = "required"
    return tools, tool_choice


def _parse_generation_config(body: dict) -> dict:
    gc = body.get("generationConfig")
    if gc is None:
        return {}
    if not isinstance(gc, dict):
        raise APIError(400, "'generationConfig' must be a JSON object")
    out: dict = {}

    if "maxOutputTokens" in gc and gc["maxOutputTokens"] is not None:
        mt = gc["maxOutputTokens"]
        if isinstance(mt, bool) or not isinstance(mt, int) or mt <= 0:
            raise APIError(400, "'generationConfig.maxOutputTokens' must be a positive integer")
        out["max_completion_tokens"] = mt

    if "temperature" in gc and gc["temperature"] is not None:
        temp = gc["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0:
            raise APIError(400, "'generationConfig.temperature' must be a non-negative number")
        out["temperature"] = float(temp)

    if "topP" in gc and gc["topP"] is not None:
        tp = gc["topP"]
        if isinstance(tp, bool) or not isinstance(tp, (int, float)) or not math.isfinite(tp) or not (0 < tp <= 1):
            raise APIError(400, "'generationConfig.topP' must be in (0, 1]")
        out["top_p"] = float(tp)

    if "presencePenalty" in gc and gc["presencePenalty"] is not None:
        pp = gc["presencePenalty"]
        if isinstance(pp, bool) or not isinstance(pp, (int, float)) or not math.isfinite(pp) or not (-2 <= pp <= 2):
            raise APIError(400, "'generationConfig.presencePenalty' must be in [-2, 2]")
        out["presence_penalty"] = float(pp)

    if "stopSequences" in gc and gc["stopSequences"] is not None:
        ss = gc["stopSequences"]
        if not isinstance(ss, list) or not all(isinstance(s, str) and s for s in ss):
            raise APIError(400, "'generationConfig.stopSequences' entries must be non-empty strings")
        out["stop"] = ss

    tc = gc.get("thinkingConfig")
    if tc is not None:
        if not isinstance(tc, dict):
            raise APIError(400, "'generationConfig.thinkingConfig' must be an object")
        budget = tc.get("thinkingBudget")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < -1:
                raise APIError(400, "'thinkingConfig.thinkingBudget' must be >= -1")
        inc = tc.get("includeThoughts")
        lvl = tc.get("thinkingLevel")
        if budget == 0:
            out["chat_template_kwargs"] = {"enable_thinking": False}
        elif isinstance(budget, int) and budget > 0:
            out["chat_template_kwargs"] = {"enable_thinking": True}
            out["thinking_budget"] = budget
        elif inc is True or (isinstance(lvl, str) and lvl):
            out["chat_template_kwargs"] = {"enable_thinking": True}

    mime = gc.get("responseMimeType")
    if mime == "application/json":
        rs = gc.get("responseSchema")
        if rs is not None:
            if not isinstance(rs, dict):
                raise APIError(400, "'generationConfig.responseSchema' must be an object")
            out["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "gemini_response",
                    "schema": normalize_schema(rs),
                },
            }
        else:
            out["response_format"] = {"type": "json_object"}
    return out


def to_chat_body(body: dict) -> dict:
    """Convert a Gemini generateContent/countTokens JSON body to a Splash Chat body."""
    if not isinstance(body, dict):
        raise APIError(400, "request body must be a JSON object")

    tools, tool_choice = _parse_tools(body)
    gen = _parse_generation_config(body)

    messages: list[dict] = []
    si = body.get("systemInstruction")
    if si is not None:
        if not isinstance(si, dict):
            raise APIError(400, "'systemInstruction' must be a JSON object")
        parts = si.get("parts")
        if parts is not None:
            if not isinstance(parts, list):
                raise APIError(400, "'systemInstruction.parts' must be an array")
            texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
            if texts:
                messages.append({"role": "system", "content": "\n".join(texts)})

    contents = body.get("contents")
    if not isinstance(contents, list) or not contents:
        raise APIError(400, "'contents' must be a non-empty array")

    pending_calls: dict[str, deque[str]] = defaultdict(deque)
    next_call_id = 1

    def build_tool_msg(fr: dict) -> dict:
        nonlocal next_call_id
        if not isinstance(fr, dict):
            raise APIError(400, "'functionResponse' part must be an object")
        name = fr.get("name")
        if not isinstance(name, str) or not name:
            raise APIError(400, "'functionResponse.name' must be a non-empty string")
        call_id = fr.get("id")
        if not isinstance(call_id, str) or not call_id:
            queue = pending_calls.get(name)
            if queue:
                call_id = queue.popleft()
            else:
                call_id = f"call_{next_call_id}"
                next_call_id += 1
        else:
            queue = pending_calls.get(name)
            if queue and call_id in queue:
                queue.remove(call_id)
        resp = fr.get("response")
        content = resp if isinstance(resp, str) else json_codec.dumps(resp if resp is not None else {})
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    for turn in contents:
        if not isinstance(turn, dict):
            raise APIError(400, "Each entry in 'contents' must be an object")
        role = turn.get("role") or "user"
        if role not in ("user", "model", "function"):
            raise APIError(400, f"Unsupported role in 'contents': {role}")
        parts = turn.get("parts")
        if not isinstance(parts, list):
            raise APIError(400, "Each entry in 'contents' requires an array 'parts'")

        if role == "model":
            reasoning_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            model_tool_msgs: list[dict] = []
            for p in parts:
                if not isinstance(p, dict):
                    continue
                # Some clients (e.g. agy 1.6.x) send functionResponse under role="model".
                if "functionResponse" in p:
                    model_tool_msgs.append(build_tool_msg(p["functionResponse"]))
                    continue
                # Preserve thought text (prevents multi-turn tool-loop amnesia);
                # opaque thoughtSignature is silently ignored.
                if p.get("thought") is True:
                    if isinstance(p.get("text"), str):
                        reasoning_parts.append(p["text"])
                    continue
                if isinstance(p.get("text"), str):
                    text_parts.append(p["text"])
                if "functionCall" in p:
                    fc = p["functionCall"]
                    if not isinstance(fc, dict):
                        raise APIError(400, "'functionCall' part must be an object")
                    fc_name = fc.get("name")
                    if not isinstance(fc_name, str) or not fc_name:
                        raise APIError(400, "'functionCall.name' must be a non-empty string")
                    fc_id = fc.get("id")
                    if not isinstance(fc_id, str) or not fc_id:
                        fc_id = f"call_{next_call_id}"
                        next_call_id += 1
                    pending_calls[fc_name].append(fc_id)
                    args = fc.get("args")
                    args_json = json_codec.dumps(args if isinstance(args, dict) else {})
                    tool_calls.append(
                        {
                            "id": fc_id,
                            "type": "function",
                            "function": {"name": fc_name, "arguments": args_json},
                        }
                    )
            if text_parts or tool_calls or reasoning_parts:
                msg: dict = {
                    "role": "assistant",
                    "content": "".join(text_parts) or None,
                }
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                messages.append(msg)
            messages.extend(model_tool_msgs)
        else:
            tool_msgs: list[dict] = []
            user_parts: list[dict] = []
            has_media = False
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "functionResponse" in p:
                    tool_msgs.append(build_tool_msg(p["functionResponse"]))
                elif isinstance(p.get("text"), str):
                    user_parts.append({"type": "text", "text": p["text"]})
                elif "inlineData" in p:
                    idata = p["inlineData"]
                    if not isinstance(idata, dict):
                        raise APIError(400, "'inlineData' part must be an object")
                    mime = idata.get("mimeType")
                    data = idata.get("data")
                    if not isinstance(mime, str) or not mime or not isinstance(data, str) or not data:
                        raise APIError(400, "'inlineData' requires non-empty 'mimeType' and 'data'")
                    if mime not in _ALLOWED_IMAGE_MIMES:
                        raise APIError(400, f"Unsupported inlineData mimeType: {mime}")
                    user_parts.append(media_part(f"data:{mime};base64,{data}", "image_url"))
                    has_media = True
            # Emit tool messages FIRST, then remaining user text/images.
            messages.extend(tool_msgs)
            if user_parts:
                content = (
                    media_content(user_parts, apart=True)
                    if has_media
                    else "\n".join(p["text"] for p in user_parts)
                )
                messages.append({"role": "user", "content": content})

    if not messages:
        raise APIError(400, "'contents' produced no messages")

    chat: dict = {"messages": messages}
    if tools:
        chat["tools"] = tools
    if tool_choice is not None:
        chat["tool_choice"] = tool_choice
    chat.update(gen)
    return chat


def _image_paths(contents):
    if not isinstance(contents, list):
        return
    for i, turn in enumerate(contents):
        if not isinstance(turn, dict):
            continue
        for j, part in enumerate(turn.get("parts") or ()):
            if isinstance(part, dict) and "inlineData" in part:
                yield f"contents[{i}].parts[{j}].inlineData"


def finish_reason(result) -> str:
    if result.reason == "length":
        return "MAX_TOKENS"
    return "STOP"


def usage_metadata(result, reasoning_tokens=None) -> dict:
    prompt_toks = int(result.prompt_tokens)
    comp_toks = int(result.completion_tokens)
    eff_thoughts = min(int(reasoning_tokens or 0), comp_toks)
    eff_candidates = comp_toks - eff_thoughts
    meta = {
        "promptTokenCount": prompt_toks,
        "candidatesTokenCount": eff_candidates,
        "totalTokenCount": prompt_toks + eff_candidates + eff_thoughts,
    }
    if eff_thoughts > 0:
        meta["thoughtsTokenCount"] = eff_thoughts
    matched = int(getattr(result.cache, "matched_tokens", 0) or 0)
    if matched > 0:
        meta["cachedContentTokenCount"] = matched
    return meta


def _function_call_part(tc: dict) -> dict:
    fn = tc.get("function") or {}
    raw_args = fn.get("arguments")
    args = {}
    if isinstance(raw_args, str) and raw_args:
        try:
            parsed = json_codec.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except ValueError:
            args = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    return {
        "functionCall": {
            "id": tc.get("id") or "",
            "name": fn.get("name") or "",
            "args": args,
        }
    }


def response_body(collected, job) -> dict:
    parts: list[dict] = []
    if collected.reasoning:
        parts.append({"thought": True, "text": collected.reasoning})
    if collected.content or (not collected.reasoning and not collected.tool_calls):
        parts.append({"text": collected.content or ""})
    for tc in collected.tool_calls or ():
        parts.append(_function_call_part(tc))
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason(collected.result),
            }
        ],
        "usageMetadata": usage_metadata(collected.result, job.reasoning_tokens),
    }


def post_generate(exchange, body, deadline):
    _reject_query_key(exchange.path)
    streamed = exchange.route.endswith(":streamGenerateContent")
    chat = to_chat_body(body)
    _, flags = request_fields.generation(chat)
    with oldest_image_named(_image_paths(body.get("contents"))):
        job = exchange.app.prepare(
            chat,
            deadline=deadline,
            flags=flags,
            output_field="maxOutputTokens",
            stop_field="stopSequences",
        )
    respond = stream if streamed else complete
    return job, partial(respond, exchange)


def post_count_tokens(exchange, body, deadline):
    _reject_query_key(exchange.path)
    chat = to_chat_body(body)
    with oldest_image_named(_image_paths(body.get("contents"))):
        tokens = exchange.app.count_tokens(chat, deadline=deadline)
    exchange.send_json(200, {"totalTokens": tokens})


def complete(exchange, job):
    collected = exchange.collect(job)
    exchange.send_json(200, response_body(collected, job))


def stream(exchange, job):
    def start():
        exchange.start_event_stream()

    def on_text(field, text):
        if field == "reasoning_content":
            part = {"thought": True, "text": text}
        else:
            part = {"text": text}
        exchange.sse({"candidates": [{"content": {"role": "model", "parts": [part]}}]})

    def send_error(error):
        exchange.sse(ERRORS.payload(error))

    def run():
        collected = exchange.collect(
            job,
            on_start=start,
            streaming=True,
            on_text=on_text,
            on_tool_delta=lambda _delta: None,
            on_idle=exchange.sse_keepalive,
        )
        fc_parts = [_function_call_part(tc) for tc in (collected.tool_calls or ())]
        exchange.sse(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": fc_parts},
                        "finishReason": finish_reason(collected.result),
                    }
                ],
                "usageMetadata": usage_metadata(collected.result, job.reasoning_tokens),
            }
        )

    exchange.guarded_stream(job, run, send_error)


class GeminiErrors(ErrorDialect):
    STATUS_MAP = {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        408: "DEADLINE_EXCEEDED",
        429: "RESOURCE_EXHAUSTED",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }

    def payload(self, error):
        status_name = self.STATUS_MAP.get(
            error.status,
            "INTERNAL" if error.status >= 500 else "INVALID_ARGUMENT",
        )
        return {
            "error": {
                "code": error.status,
                "message": error.message,
                "status": status_name,
            }
        }


ERRORS = GeminiErrors()
