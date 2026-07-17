from forge_code import Pico
from forge_code.evaluation.replay import ReplayDriver, ReplayModelClient
from forge_code.evaluation.replay.driver import REPLAY_EXHAUSTED_FINAL
from forge_code.evaluation.replay.extractor import DEFAULT_CASES_DIR, load_case

CASE_NAME = "replay-readme_intro_locked"
RECOVERY_CASE_NAME = "replay-invalid_patch_recovery"


def _load(name):
    return load_case(DEFAULT_CASES_DIR / f"{name}.json")


def test_replay_model_client_flags_exhaustion():
    client = ReplayModelClient(['<final>ok</final>'])

    assert client.complete("p", 8) == "<final>ok</final>"
    assert not client.exhausted
    assert client.complete("p", 8) == REPLAY_EXHAUSTED_FINAL
    assert client.exhausted
    assert client.calls == 2


def test_driver_replays_case_and_matches_delivery(tmp_path):
    case = _load(CASE_NAME)

    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    assert not result.exhausted
    assert not result.fixture_drift
    assert result.unused_outputs == 0
    assert result.model_calls == len(case["turns"])
    assert result.tape.drivable
    assert result.run_dir.exists()
    assert (result.run_dir / "trace.jsonl").exists()
    assert (result.run_dir / "report.json").exists()
    assert Pico.content_digest(result.final_answer) == case["final_delivery"]["final_answer_digest"]
    assert result.task_state["stop_reason"] == case["final_delivery"]["stop_reason"]


def test_driver_reproduces_tool_result_digests(tmp_path):
    case = _load(RECOVERY_CASE_NAME)

    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    fresh_tools = result.tape.tool_events()
    expected_tools = [turn for turn in case["turns"] if turn["tool"] is not None]
    assert len(fresh_tools) == len(expected_tools)
    for fresh, expected in zip(fresh_tools, expected_tools):
        assert fresh["name"] == expected["tool"]["name"]
        assert fresh["result_digest"] == expected["expected_result_digest"]
        assert fresh["tool_status"] == expected["expected_tool_status"]


def test_driver_detects_fixture_drift(tmp_path):
    case = _load(CASE_NAME)
    case["fixture"]["snapshot_id"] = "sha256:deadbeef"

    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    assert result.fixture_drift
