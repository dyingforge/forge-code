import json
from http.client import HTTPMessage
from unittest.mock import patch

from forge_code.contracts.model import ModelRequest
from forge_code.providers.clients import OpenAICompatibleModelClient


class _FakeResponse:
    def __init__(self, body, content_type="application/json"):
        self._body = body.encode("utf-8")
        self.headers = HTTPMessage()
        self.headers["Content-Type"] = content_type

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_openai_respond_parses_native_function_call():
    client = OpenAICompatibleModelClient(
        model="gpt-test",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        temperature=0,
        timeout=5,
    )
    body = {
        "id": "resp_1",
        "output": [
            {
                "type": "function_call",
                "name": "read_file",
                "call_id": "call_123",
                "arguments": '{"path":"README.md","start":1,"end":10}',
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 0}},
    }

    with patch("urllib.request.urlopen", return_value=_FakeResponse(json.dumps(body))):
        response = client.respond(
            ModelRequest(
                prompt="read readme",
                max_output_tokens=64,
                tools=[{"type": "function", "name": "read_file", "parameters": {"type": "object"}, "strict": True}],
            )
        )

    assert response.response_id == "resp_1"
    assert response.primary.kind == "tool"
    assert response.primary.name == "read_file"
    assert response.primary.call_id == "call_123"
    assert response.primary.arguments["path"] == "README.md"
    assert client.last_completion_metadata["output_tokens"] == 5


def test_openai_complete_payload_includes_tools():
    client = OpenAICompatibleModelClient(
        model="gpt-test",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        temperature=0,
        timeout=5,
    )
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(json.dumps({"id": "resp_2", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Done."}]}]}))

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        client.respond(
            ModelRequest(
                prompt="hi",
                max_output_tokens=32,
                tools=[{"type": "function", "name": "list_files", "parameters": {"type": "object"}, "strict": True}],
                tool_choice="auto",
            )
        )

    assert captured["url"].endswith("/responses")
    assert captured["payload"]["tools"][0]["name"] == "list_files"
    assert captured["payload"]["tool_choice"] == "auto"
    assert captured["payload"]["parallel_tool_calls"] is True


def test_openai_rejects_malformed_function_arguments_before_execution():
    client = OpenAICompatibleModelClient(
        model="gpt-test",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        temperature=0,
        timeout=5,
    )
    body = {
        "id": "resp_bad",
        "output": [
            {
                "type": "function_call",
                "name": "read_file",
                "call_id": "call_bad",
                "arguments": '{"path":',
            }
        ],
    }

    with patch("urllib.request.urlopen", return_value=_FakeResponse(json.dumps(body))):
        response = client.respond(ModelRequest(prompt="read", max_output_tokens=32))

    assert response.primary.kind == "tool"
    assert response.primary.argument_error


def test_openai_sse_aggregates_function_call_arguments():
    client = OpenAICompatibleModelClient(
        model="gpt-test",
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        temperature=0,
        timeout=5,
    )
    events = [
        {
            "type": "response.output_item.added",
            "response_id": "resp_sse",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_sse",
                "name": "read_file",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "response_id": "resp_sse",
            "output_index": 0,
            "delta": '{"path":"README.md",',
        },
        {
            "type": "response.function_call_arguments.delta",
            "response_id": "resp_sse",
            "output_index": 0,
            "delta": '"start":1,"end":2}',
        },
        {
            "type": "response.completed",
            "response": {"id": "resp_sse", "output": []},
        },
    ]
    body = "\n".join(f"data: {json.dumps(event)}" for event in events)

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(body, "text/event-stream"),
    ):
        response = client.respond(ModelRequest(prompt="read", max_output_tokens=32))

    assert response.response_id == "resp_sse"
    assert response.primary.kind == "tool"
    assert response.primary.call_id == "call_sse"
    assert response.primary.arguments == {"path": "README.md", "start": 1, "end": 2}
