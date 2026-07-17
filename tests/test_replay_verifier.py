import copy

from forge_code.evaluation.replay import ReplayDriver, verify_case
from forge_code.evaluation.replay.extractor import DEFAULT_CASES_DIR, load_case

CASE_NAME = "replay-readme_intro_locked"
RECOVERY_CASE_NAME = "replay-invalid_patch_recovery"


def _load(name):
    return load_case(DEFAULT_CASES_DIR / f"{name}.json")


def test_verify_passes_on_matching_replay(tmp_path):
    case = _load(CASE_NAME)
    driver = ReplayDriver(workspace_root=tmp_path)

    on_result = driver.drive(case)
    off_result = driver.drive(case, feature_flags={"memory": False, "relevant_memory": False})
    row = verify_case(case, on_result, off_result)

    assert row["passed"]
    assert row["failure_category"] is None
    assert row["layers"] == {"harness": True, "context": True, "memory": True, "recovery": True}
    assert row["memory"]["measured"]


def test_verify_flags_result_mismatch(tmp_path):
    case = _load(RECOVERY_CASE_NAME)
    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    tampered = copy.deepcopy(case)
    for turn in tampered["turns"]:
        if turn["tool"] is not None:
            turn["expected_result_digest"] = "sha256:deadbeef"
            break
    row = verify_case(tampered, result)

    assert not row["passed"]
    assert not row["harness"]["result_consistent"]
    assert row["failure_category"] == "result_mismatch"


def test_verify_flags_context_regression(tmp_path):
    case = _load(CASE_NAME)
    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    tampered = copy.deepcopy(case)
    tampered["context_baseline"]["total_prompt_chars"] = 10
    row = verify_case(tampered, result)

    assert not row["passed"]
    assert row["layers"]["harness"]
    assert row["context"]["regressed"]
    assert row["failure_category"] == "context_regression"


def test_verify_recovery_layer_correct(tmp_path):
    case = _load(RECOVERY_CASE_NAME)
    result = ReplayDriver(workspace_root=tmp_path).drive(case)

    row = verify_case(case, result)

    assert row["layers"]["recovery"]
    assert not row["recovery"]["false_accept"]
    assert set(case["recovery_expectations"]["expected_events"]).issubset(set(row["recovery"]["observed_events"]))
