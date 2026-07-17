from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext
from forge_code.evaluation.replay import ReplayTape


def build_agent(tmp_path, outputs, feature_flags=None):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    (tmp_path / "hello.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    workspace = WorkspaceContext.build(tmp_path)
    store = SessionStore(tmp_path / ".forge-code" / "sessions")
    return Pico(
        model_client=FakeModelClient(outputs),
        workspace=workspace,
        session_store=store,
        approval_policy="auto",
        feature_flags=feature_flags,
    )


def run_recorded_agent(tmp_path):
    agent = build_agent(
        tmp_path,
        [
            '<tool>{"name":"read_file","args":{"path":"hello.txt","start":1,"end":3}}</tool>',
            "<final>Done.</final>",
        ],
        feature_flags={"replay_tape": True},
    )
    agent.ask("Inspect hello.txt")
    return agent


def test_tape_not_written_when_flag_disabled(tmp_path):
    agent = build_agent(tmp_path, ["<final>Done.</final>"])
    agent.ask("Just answer")

    tape_path = agent.run_store.replay_tape_path(agent.current_task_state.run_id)
    assert not tape_path.exists()


def test_tape_written_when_flag_enabled(tmp_path):
    agent = run_recorded_agent(tmp_path)

    tape_path = agent.run_store.replay_tape_path(agent.current_task_state.run_id)
    assert tape_path.exists()


def test_replay_tape_reader_exposes_case_evidence(tmp_path):
    agent = run_recorded_agent(tmp_path)
    run_dir = agent.run_store.run_dir(agent.current_task_state.run_id)

    tape = ReplayTape.load(run_dir)

    assert not tape.degraded
    assert tape.drivable
    assert tape.user_input() == "Inspect hello.txt"
    outputs = tape.model_outputs()
    assert len(outputs) == 2
    assert outputs[-1] == "<final>Done.</final>"
    tool_events = tape.tool_events()
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "read_file"
    assert tool_events[0]["result_digest"] == Pico.content_digest(tool_events[0]["result"])
    assert tape.final_answer() == "Done."
    assert tape.final_answer_digest() == Pico.content_digest("Done.")


def test_replay_tape_result_is_untruncated(tmp_path):
    (tmp_path / "big.txt").write_text("\n".join("x" * 60 for _ in range(20)) + "\n", encoding="utf-8")
    agent = build_agent(
        tmp_path,
        [
            '<tool>{"name":"read_file","args":{"path":"big.txt","start":1,"end":20}}</tool>',
            "<final>ok</final>",
        ],
        feature_flags={"replay_tape": True},
    )
    agent.ask("read big")

    tape = ReplayTape.load(agent.run_store.run_dir(agent.current_task_state.run_id))
    tool_events = tape.tool_events()
    assert len(tool_events) == 1
    assert len(tool_events[0]["result"]) > 500


def test_replay_tape_degrades_from_trace_when_tape_missing(tmp_path):
    agent = run_recorded_agent(tmp_path)
    run_dir = agent.run_store.run_dir(agent.current_task_state.run_id)
    agent.run_store.replay_tape_path(agent.current_task_state.run_id).unlink()

    tape = ReplayTape.load(run_dir)

    assert tape.degraded
    assert not tape.drivable
    assert tape.user_input() == "Inspect hello.txt"
    assert tape.tool_events()[0]["name"] == "read_file"
    assert tape.final_answer() == "Done."
