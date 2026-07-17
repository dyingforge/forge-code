import json

from forge_code.evaluation.metrics import write_benchmark_core_report
from forge_code.evaluation.replay import (
    REPLAY_REGRESSION_SCHEMA_VERSION,
    evaluate_gate,
    run_replay_regression,
    summarize_trend,
)


def test_run_replay_regression_writes_artifact(tmp_path):
    artifact_path = tmp_path / "replay-regression-v1.json"

    artifact = run_replay_regression(artifact_path=artifact_path, workspace_root=tmp_path / "ws")

    assert artifact_path.exists()
    assert artifact["schema_version"] == REPLAY_REGRESSION_SCHEMA_VERSION
    assert artifact["artifact_type"] == "replay-regression-v1"
    assert artifact["reproducibility"]["driver"] == "recorded"
    assert artifact["summary"]["total_cases"] == len(artifact["rows"]) >= 3
    assert artifact["summary"]["pass_rate"] == 1.0
    assert artifact["summary"]["recovery_false_accept_rate"] == 0.0
    for row in artifact["rows"]:
        assert row["passed"]


def test_evaluate_gate_blocks_false_accept():
    clean = {"summary": {"pass_rate": 1.0, "context_regression_rate": 0.0, "recovery_false_accept_rate": 0.0}}
    dirty = {"summary": {"pass_rate": 1.0, "context_regression_rate": 0.0, "recovery_false_accept_rate": 0.5}}

    assert evaluate_gate(clean)["passed"]
    gate = evaluate_gate(dirty)
    assert not gate["passed"]
    assert any("false_accept" in reason for reason in gate["reasons"])


def test_evaluate_gate_blocks_pass_rate_below_baseline():
    baseline = {"summary": {"pass_rate": 1.0, "context_regression_rate": 0.0, "recovery_false_accept_rate": 0.0}}
    regressed = {"summary": {"pass_rate": 0.8, "context_regression_rate": 0.0, "recovery_false_accept_rate": 0.0}}

    gate = evaluate_gate(regressed, baseline_artifact=baseline)

    assert not gate["passed"]
    assert any("pass_rate" in reason for reason in gate["reasons"])


def test_summarize_trend_orders_metrics():
    artifacts = [
        {"runtime": {"commit_sha": "aaa"}, "captured_at": "t1", "summary": {"pass_rate": 0.9, "context_regression_rate": 0.1, "memory_benefit_rate": 0.5, "recovery_false_accept_rate": 0.0}},
        {"runtime": {"commit_sha": "bbb"}, "captured_at": "t2", "summary": {"pass_rate": 1.0, "context_regression_rate": 0.0, "memory_benefit_rate": 0.6, "recovery_false_accept_rate": 0.0}},
    ]

    trend = summarize_trend(artifacts)

    assert [point["commit_sha"] for point in trend] == ["aaa", "bbb"]
    assert trend[1]["pass_rate"] == 1.0


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_core_report_includes_replay_section(tmp_path):
    harness = _write_json(tmp_path / "harness.json", {"summary": {"total_tasks": 12, "pass_rate": 1.0, "within_budget_rate": 1.0, "verifier_pass_rate": 1.0}})
    context = _write_json(tmp_path / "context.json", {"config_count": 12, "summary": {"avg_full_prompt_chars": 100.0, "avg_raw_prompt_chars": 200.0, "avg_prompt_compression_ratio": 0.5, "max_prompt_compression_ratio": 0.6, "current_request_preserved_rate": 1.0}})
    memory = _write_json(tmp_path / "memory.json", {"variants": {"memory_on": {"repeated_reads": 0, "avg_tool_steps": 2.0, "correct_rate": 1.0, "memory_hit_rate": 0.8}, "memory_off": {"repeated_reads": 3}}})
    recovery = _write_json(tmp_path / "recovery.json", {"variants": {"resume_enabled": {"summary": {"resume_success_rate": 1.0, "stale_reanchor_rate": 1.0, "workspace_drift_detection_rate": 1.0, "resume_false_accept_rate": 0.0}}}})
    replay = _write_json(tmp_path / "replay.json", {"summary": {"total_cases": 3, "pass_rate": 1.0, "structure_match_rate": 1.0, "context_regression_rate": 0.0, "memory_benefit_rate": 0.33, "recovery_false_accept_rate": 0.0}})

    report_text = write_benchmark_core_report(
        report_path=tmp_path / "core.md",
        harness_artifact_path=harness,
        context_artifact_path=context,
        memory_artifact_path=memory,
        recovery_artifact_path=recovery,
        replay_artifact_path=replay,
    )

    assert "## Replay Regression" in report_text
    assert "structure_match_rate" in report_text


def test_core_report_omits_replay_when_not_provided(tmp_path):
    harness = _write_json(tmp_path / "harness.json", {"summary": {"total_tasks": 12, "pass_rate": 1.0, "within_budget_rate": 1.0, "verifier_pass_rate": 1.0}})
    context = _write_json(tmp_path / "context.json", {"config_count": 12, "summary": {"avg_full_prompt_chars": 100.0, "avg_raw_prompt_chars": 200.0, "avg_prompt_compression_ratio": 0.5, "max_prompt_compression_ratio": 0.6, "current_request_preserved_rate": 1.0}})
    memory = _write_json(tmp_path / "memory.json", {"variants": {"memory_on": {"repeated_reads": 0, "avg_tool_steps": 2.0, "correct_rate": 1.0, "memory_hit_rate": 0.8}, "memory_off": {"repeated_reads": 3}}})
    recovery = _write_json(tmp_path / "recovery.json", {"variants": {"resume_enabled": {"summary": {"resume_success_rate": 1.0, "stale_reanchor_rate": 1.0, "workspace_drift_detection_rate": 1.0, "resume_false_accept_rate": 0.0}}}})

    report_text = write_benchmark_core_report(
        report_path=tmp_path / "core.md",
        harness_artifact_path=harness,
        context_artifact_path=context,
        memory_artifact_path=memory,
        recovery_artifact_path=recovery,
    )

    assert "## Replay Regression" not in report_text
