from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext
from forge_code.agent_loop import AgentLoop
from forge_code.contracts.model import FinalAction, ModelResponse, ToolCallAction


def build_agent(tmp_path, outputs):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    workspace = WorkspaceContext.build(tmp_path)
    store = SessionStore(tmp_path / ".forge-code" / "sessions")
    return Pico(
        model_client=FakeModelClient(outputs),
        workspace=workspace,
        session_store=store,
        approval_policy="auto",
    )


def test_agent_loop_runs_same_control_flow_as_pico_ask(tmp_path):
    (tmp_path / "hello.txt").write_text("alpha\n", encoding="utf-8")
    agent = build_agent(
        tmp_path,
        [
            '<tool>{"name":"read_file","args":{"path":"hello.txt","start":1,"end":1}}</tool>',
            "<final>Done.</final>",
        ],
    )

    answer = AgentLoop(agent).run("Inspect hello.txt")

    assert answer == "Done."
    assert agent.current_task_state.status == "completed"
    assert agent.run_store.report_path(agent.current_task_state.run_id).exists()


def test_pico_ask_delegates_to_agent_loop(tmp_path):
    agent = build_agent(tmp_path, ["<final>Facade works.</final>"])

    assert agent.ask("Use facade") == "Facade works."


class _NativeModelClient:
    supports_prompt_cache = False
    supports_native_tools = True
    last_completion_metadata = {}

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def respond(self, request):
        self.requests.append(request)
        return self.responses.pop(0)


def test_agent_loop_executes_all_native_tool_calls(tmp_path):
    (tmp_path / "hello.txt").write_text("alpha\n", encoding="utf-8")
    calls = [
        {
            "type": "function_call",
            "name": "list_files",
            "call_id": "call_list",
            "arguments": '{"path":"."}',
        },
        {
            "type": "function_call",
            "name": "read_file",
            "call_id": "call_read",
            "arguments": '{"path":"hello.txt","start":1,"end":1}',
        },
    ]
    client = _NativeModelClient(
        [
            ModelResponse(
                response_id="resp_tools",
                actions=[
                    ToolCallAction(
                        name="list_files",
                        call_id="call_list",
                        arguments={"path": "."},
                    ),
                    ToolCallAction(
                        name="read_file",
                        call_id="call_read",
                        arguments={"path": "hello.txt", "start": 1, "end": 1},
                    ),
                ],
                output_items=calls,
            ),
            ModelResponse(actions=[FinalAction(text="Done.")], raw_text="Done."),
        ]
    )
    workspace = WorkspaceContext.build(tmp_path)
    agent = Pico(
        model_client=client,
        workspace=workspace,
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )

    assert agent.ask("Inspect files") == "Done."
    outputs = client.requests[1].input_items
    assert client.requests[1].previous_response_id == "resp_tools"
    assert {item["call_id"] for item in outputs} == {"call_list", "call_read"}
    assert all(item["type"] == "function_call_output" for item in outputs)


def test_agent_loop_falls_back_to_full_output_without_response_id(tmp_path):
    call = {
        "type": "function_call",
        "name": "list_files",
        "call_id": "call_list",
        "arguments": '{"path":"."}',
    }
    client = _NativeModelClient(
        [
            ModelResponse(
                actions=[
                    ToolCallAction(
                        name="list_files",
                        call_id="call_list",
                        arguments={"path": "."},
                    )
                ],
                output_items=[call],
            ),
            ModelResponse(actions=[FinalAction(text="Done.")], raw_text="Done."),
        ]
    )
    agent = Pico(
        model_client=client,
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )

    assert agent.ask("List files") == "Done."
    assert client.requests[1].previous_response_id is None
    assert client.requests[1].input_items[0] == call
    assert client.requests[1].input_items[1]["type"] == "function_call_output"
