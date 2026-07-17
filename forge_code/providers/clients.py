"""模型后端适配层。"""

from __future__ import annotations

import json
import time
from http.client import RemoteDisconnected
import urllib.error
import urllib.request
from typing import Any

from ..contracts.model import FinalAction, ModelRequest, ModelResponse, RetryAction, ToolCallAction
from ..validation.output_parser import parse_model_text

OPENAI_COMPATIBLE_USER_AGENT = "forge-code/0.1"


def _as_model_request(prompt, max_new_tokens, **kwargs) -> ModelRequest:
    if isinstance(prompt, ModelRequest):
        return prompt
    return ModelRequest(
        prompt=str(prompt),
        max_output_tokens=int(max_new_tokens),
        tools=list(kwargs.get("tools") or []),
        tool_choice=kwargs.get("tool_choice", "auto"),
        prompt_cache_key=kwargs.get("prompt_cache_key"),
        prompt_cache_retention=kwargs.get("prompt_cache_retention"),
        temperature=kwargs.get("temperature"),
        previous_response_id=kwargs.get("previous_response_id"),
        input_items=list(kwargs.get("input_items") or []),
        parallel_tool_calls=bool(kwargs.get("parallel_tool_calls", True)),
    )


class FakeModelClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.requests = []
        self.supports_prompt_cache = False
        self.last_completion_metadata = {}
        self.supports_native_tools = False

    def complete(self, prompt, max_new_tokens, **kwargs):
        self.prompts.append(prompt)
        if not getattr(self, "last_completion_metadata", None):
            self.last_completion_metadata = {}
        if not self.outputs:
            raise RuntimeError("fake model ran out of outputs")
        item = self.outputs.pop(0)
        if isinstance(item, ModelResponse):
            self.last_completion_metadata = dict(item.metadata)
            return item.raw_text or json.dumps([action.model_dump() for action in item.actions], ensure_ascii=True)
        if isinstance(item, ToolCallAction):
            return f'<tool>{json.dumps({"name": item.name, "args": item.arguments}, ensure_ascii=True)}</tool>'
        if isinstance(item, FinalAction):
            return f"<final>{item.text}</final>"
        if isinstance(item, RetryAction):
            return item.notice
        if isinstance(item, dict) and item.get("type") == "function_call":
            return json.dumps(item, ensure_ascii=True)
        return str(item)

    def respond(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        text = self.complete(
            request.prompt,
            request.max_output_tokens,
            tools=request.tools,
            tool_choice=request.tool_choice,
            prompt_cache_key=request.prompt_cache_key,
            prompt_cache_retention=request.prompt_cache_retention,
            previous_response_id=request.previous_response_id,
            input_items=request.input_items,
            temperature=request.temperature,
            parallel_tool_calls=request.parallel_tool_calls,
        )
        if isinstance(text, ModelResponse):
            return text
        return ModelResponse(actions=[parse_model_text(str(text))], raw_text=str(text))


class OllamaModelClient:
    def __init__(self, model, host, temperature, top_p, timeout):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.supports_native_tools = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        return self.respond(_as_model_request(prompt, max_new_tokens, **kwargs)).raw_text

    def respond(self, request: ModelRequest) -> ModelResponse:
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "prompt": request.prompt,
            "stream": False,
            "raw": False,
            "think": False,
            "options": {
                "num_predict": request.max_output_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            },
        }
        http_request = urllib.request.Request(
            self.host + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed with HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach Ollama.\n"
                "Make sure `ollama serve` is running and the model is available.\n"
                f"Host: {self.host}\n"
                f"Model: {self.model}"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        text = data.get("response", "")
        return ModelResponse(actions=[parse_model_text(text)], raw_text=text)


def _normalize_versioned_base_url(base_url):
    base = str(base_url).rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return base


def _extract_openai_text(data):
    if data.get("output_text"):
        return data["output_text"]
    texts = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict):
                text = content.get("text")
                if text:
                    texts.append(text)
    if texts:
        return "\n".join(texts)
    choices = data.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        return text
    return ""


def _extract_function_calls(data) -> list[ToolCallAction]:
    actions = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") not in {"function_call", "tool_call"}:
            continue
        name = str(item.get("name", "")).strip()
        call_id = str(item.get("call_id") or "")
        raw_arguments = item.get("arguments", "{}")
        argument_error = ""
        if isinstance(raw_arguments, dict):
            arguments = raw_arguments
            raw_arguments = json.dumps(raw_arguments, ensure_ascii=True)
        else:
            raw_arguments = str(raw_arguments or "{}")
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                arguments = {}
                argument_error = f"function arguments are not valid JSON: {exc}"
        if not isinstance(arguments, dict):
            arguments = {}
            argument_error = "function arguments must decode to an object"
        if not call_id:
            argument_error = "function call is missing call_id"
        if name:
            actions.append(
                ToolCallAction(
                    name=name,
                    arguments=arguments,
                    call_id=call_id,
                    raw_arguments=raw_arguments,
                    argument_error=argument_error,
                )
            )
    return actions


def _extract_openai_text_from_sse(body_text):
    last_response = None
    deltas = []
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
            continue
        if event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                return text
        part = event.get("part")
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str) and text:
                return text
        item = event.get("item")
        if isinstance(item, dict):
            text = _extract_openai_text({"output": [item]})
            if text:
                return text
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
            text = _extract_openai_text(response)
            if text:
                return text
        text = _extract_openai_text(event)
        if text:
            return text
    if deltas:
        return "".join(deltas)
    if isinstance(last_response, dict):
        return _extract_openai_text(last_response)
    return ""


def _extract_openai_response_from_sse(body_text):
    last_response = {}
    response_id = ""
    deltas = []
    items = {}
    argument_deltas = {}
    for line in body_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if event.get("response_id"):
            response_id = str(event["response_id"])
        response = event.get("response")
        if isinstance(response, dict):
            last_response = response
        event_type = event.get("type", "")
        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                deltas.append(delta)
        elif event_type == "response.output_text.done":
            text = event.get("text")
            if isinstance(text, str) and text:
                deltas = [text]
        elif event_type in {"response.output_item.added", "response.output_item.done"}:
            item = event.get("item")
            index = event.get("output_index")
            if isinstance(item, dict) and isinstance(index, int):
                current = dict(items.get(index) or {})
                current.update(item)
                items[index] = current
        elif event_type == "response.function_call_arguments.delta":
            index = event.get("output_index")
            delta = event.get("delta")
            if isinstance(index, int) and isinstance(delta, str):
                argument_deltas[index] = argument_deltas.get(index, "") + delta
        elif event_type == "response.function_call_arguments.done":
            index = event.get("output_index")
            if isinstance(index, int):
                item = event.get("item")
                current = dict(items.get(index) or {})
                if isinstance(item, dict):
                    current.update(item)
                arguments = event.get("arguments")
                if isinstance(arguments, str):
                    current["arguments"] = arguments
                items[index] = current
    for index, arguments in argument_deltas.items():
        items.setdefault(index, {})["arguments"] = arguments
    response_data = dict(last_response)
    if response_id and not response_data.get("id"):
        response_data["id"] = response_id
    existing = list(response_data.get("output") or [])
    existing_ids = {item.get("id") for item in existing if isinstance(item, dict)}
    for index in sorted(items):
        item = items[index]
        if item.get("id") not in existing_ids:
            existing.append(item)
    if existing:
        response_data["output"] = existing
    text = _extract_openai_text(response_data) or "".join(deltas)
    return text, response_data


def _extract_usage_cache_details(data):
    usage = data.get("usage") or {}
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached_tokens = int(input_details.get("cached_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": cached_tokens,
        "cache_hit": cached_tokens > 0,
    }


def _build_model_response_from_openai(data: dict[str, Any], *, prompt_cache_key=None, prompt_cache_retention=None, supports_prompt_cache=False) -> ModelResponse:
    calls = _extract_function_calls(data)
    text = _extract_openai_text(data)
    actions: list[ToolCallAction | FinalAction | RetryAction]
    if calls:
        actions = list(calls)
    elif text.strip():
        actions = [FinalAction(text=text.strip())]
    else:
        actions = [RetryAction(notice="model returned an empty response")]
    metadata = {
        "prompt_cache_supported": supports_prompt_cache,
        "prompt_cache_key": prompt_cache_key,
        "prompt_cache_retention": prompt_cache_retention,
        **_extract_usage_cache_details(data),
    }
    return ModelResponse(
        actions=actions,
        response_id=str(data.get("id") or ""),
        raw_text=text,
        usage=_extract_usage_cache_details(data),
        metadata=metadata,
        output_items=[item for item in data.get("output", []) if isinstance(item, dict)],
    )


class OpenAICompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.supports_prompt_cache = any(host in self.base_url for host in ("openai.com", "right.codes"))
        self.supports_native_tools = True
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None, **kwargs):
        request = _as_model_request(
            prompt,
            max_new_tokens,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_retention=prompt_cache_retention,
            **kwargs,
        )
        return self.respond(request).raw_text

    def respond(self, request: ModelRequest) -> ModelResponse:
        self.last_completion_metadata = {}
        input_items = list(request.input_items)
        if not input_items:
            input_items = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": request.prompt,
                        }
                    ],
                }
            ]
        payload: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "max_output_tokens": request.max_output_tokens,
            "stream": False,
        }
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            payload["temperature"] = temperature
        if request.tools:
            payload["tools"] = request.tools
            payload["tool_choice"] = request.tool_choice
            payload["parallel_tool_calls"] = request.parallel_tool_calls
        if request.previous_response_id:
            payload["previous_response_id"] = request.previous_response_id
        if self.supports_prompt_cache and request.prompt_cache_key:
            payload["prompt_cache_key"] = request.prompt_cache_key
        if self.supports_prompt_cache and request.prompt_cache_retention:
            payload["prompt_cache_retention"] = request.prompt_cache_retention

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": OPENAI_COMPATIBLE_USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        http_request = urllib.request.Request(
            self.base_url + "/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        attempts = 3
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                    response_headers = getattr(response, "headers", {}) or {}
                    content_type = response_headers.get("Content-Type", "")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"OpenAI-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the OpenAI-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        if content_type.startswith("text/event-stream") or body_text.lstrip().startswith("data:"):
            text, response_data = _extract_openai_response_from_sse(body_text)
            if isinstance(response_data, dict) and response_data:
                model_response = _build_model_response_from_openai(
                    response_data,
                    prompt_cache_key=request.prompt_cache_key,
                    prompt_cache_retention=request.prompt_cache_retention,
                    supports_prompt_cache=self.supports_prompt_cache,
                )
                if not model_response.raw_text and text:
                    model_response.raw_text = text
                    if not model_response.actions or model_response.actions[0].kind == "retry":
                        model_response.actions = [FinalAction(text=text.strip())] if text.strip() else model_response.actions
                self.last_completion_metadata = dict(model_response.metadata)
                return model_response
            if text:
                action = FinalAction(text=text.strip()) if text.strip() else RetryAction(notice="model returned an empty response")
                return ModelResponse(actions=[action], raw_text=text)
            raise RuntimeError("OpenAI-compatible error: could not extract text from event stream response")

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "OpenAI-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"OpenAI-compatible error: {data['error']}")
        model_response = _build_model_response_from_openai(
            data,
            prompt_cache_key=request.prompt_cache_key,
            prompt_cache_retention=request.prompt_cache_retention,
            supports_prompt_cache=self.supports_prompt_cache,
        )
        self.last_completion_metadata = dict(model_response.metadata)
        return model_response


def _extract_anthropic_text(data):
    for item in data.get("content", []):
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text:
                return text
    return ""


class AnthropicCompatibleModelClient:
    def __init__(self, model, base_url, api_key, temperature, timeout):
        self.model = model
        self.base_url = _normalize_versioned_base_url(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.supports_prompt_cache = False
        self.supports_native_tools = False
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, prompt_cache_key=None, prompt_cache_retention=None, **kwargs):
        return self.respond(
            _as_model_request(
                prompt,
                max_new_tokens,
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
                **kwargs,
            )
        ).raw_text

    def respond(self, request: ModelRequest) -> ModelResponse:
        self.last_completion_metadata = {}
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": request.prompt,
                        }
                    ],
                }
            ],
            "max_tokens": request.max_output_tokens,
            "stream": False,
        }
        temperature = request.temperature if request.temperature is not None else self.temperature
        if temperature is not None:
            payload["temperature"] = temperature

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        http_request = urllib.request.Request(
            self.base_url + "/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        attempts = 3
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(http_request, timeout=self.timeout) as response:
                    body_text = response.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Anthropic-compatible request failed with HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, RemoteDisconnected) as exc:
                if attempt < attempts - 1:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    "Could not reach the Anthropic-compatible backend.\n"
                    f"Base URL: {self.base_url}\n"
                    f"Model: {self.model}"
                ) from exc

        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Anthropic-compatible error: backend returned non-JSON content that could not be parsed"
            ) from exc
        if data.get("error"):
            raise RuntimeError(f"Anthropic-compatible error: {data['error']}")
        text = _extract_anthropic_text(data)
        if text:
            return ModelResponse(actions=[parse_model_text(text)], raw_text=text)
        raise RuntimeError("Anthropic-compatible error: could not extract text from response")
