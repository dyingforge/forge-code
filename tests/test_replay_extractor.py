import json

import pytest

from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext
from forge_code.evaluation.replay import (
    REPLAY_CASE_SCHEMA_VERSION,
    extract_case,
    freeze_baseline_cases,
    load_cases,
    validate_case,
)
from forge_code.evaluation.replay.extractor import DEFAULT_CASES_DIR
from forge_code.evaluation.replay.freeze import BASELINE_TASK_IDS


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


def test_extract_case_from_recorded_run(tmp_path):
    agent = run_recorded_agent(tmp_path)
    run_dir = agent.run_store.run_dir(agent.current_task_state.run_id)

    case = extract_case(run_dir, "replay-inspect")

    validate_case(case)
    assert case["schema_version"] == REPLAY_CASE_SCHEMA_VERSION
    assert case["user_input"] == "Inspect hello.txt"
    assert [turn["parsed_kind"] for turn in case["turns"]] == ["tool", "final"]
    tool_turn = case["turns"][0]
    assert tool_turn["tool"]["name"] == "read_file"
    assert tool_turn["expected_result_digest"].startswith("sha256:")
    assert case["final_delivery"]["stop_reason"] == "final_answer_returned"
    assert case["final_delivery"]["final_answer_digest"] == Pico.content_digest("Done.")
    assert case["context_baseline"]["prompt_count"] >= 2


def test_extract_case_rejects_non_drivable_tape(tmp_path):
    agent = build_agent(tmp_path, ["<final>Done.</final>"])
    agent.ask("Just answer")
    run_dir = agent.run_store.run_dir(agent.current_task_state.run_id)

    with pytest.raises(ValueError):
        extract_case(run_dir, "replay-nodrive")


def test_freeze_is_deterministic(tmp_path):
    freeze_baseline_cases(cases_dir=tmp_path)

    for task_id in BASELINE_TASK_IDS:
        regenerated = json.loads((tmp_path / f"replay-{task_id}.json").read_text(encoding="utf-8"))
        committed = json.loads((DEFAULT_CASES_DIR / f"replay-{task_id}.json").read_text(encoding="utf-8"))
        assert regenerated == committed


def test_committed_baseline_cases_are_valid():
    cases = load_cases()

    assert len(cases) >= len(BASELINE_TASK_IDS)
    for case in cases:
        validate_case(case)
        assert case["source_run_id"] == ""
        assert case["captured_at"] == ""
        assert case["runtime_identity"]["cwd"] == ""
        assert case["fixture"]["snapshot_id"].startswith("sha256:")
