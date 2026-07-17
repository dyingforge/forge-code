"""Replay regression scorecard。

驱动全部 case 的 memory on/off 变体、逐 case 四层判分，聚合成
replay-regression-v1.json；并提供跨 commit 趋势与 CI 门禁判定，用于长期回归。
"""

import json
from pathlib import Path

from ..evaluator import DEFAULT_TIMEZONE, _git_value, _now_in_timezone
from .driver import ReplayDriver
from .extractor import load_cases
from .verifier import verify_case

REPLAY_REGRESSION_SCHEMA_VERSION = 1
DEFAULT_REPLAY_REGRESSION_ARTIFACT_PATH = Path("artifacts/replay-regression-v1.json")
FAILURE_CATEGORIES = (
    "replay_exhausted",
    "fixture_drift",
    "sequence_drift",
    "result_mismatch",
    "budget_exceeded",
    "delivery_mismatch",
    "context_regression",
    "recovery_false_accept",
    "recovery_incorrect",
    "memory_regression",
)


def _repo_root():
    return Path(__file__).resolve().parents[3]


def _rate(count, total):
    return (count / total) if total else 0.0


def summarize_rows(rows):
    rows = list(rows)
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    structure_matches = sum(1 for row in rows if row["harness"]["structure_match"])
    context_regressions = sum(1 for row in rows if row["context"]["regressed"])
    measured_memory = [row for row in rows if row["memory"].get("measured")]
    memory_benefits = sum(1 for row in measured_memory if row["memory"].get("benefit_observed"))
    false_accepts = sum(1 for row in rows if row["recovery"]["false_accept"])
    failure_category_counts = {}
    for row in rows:
        category = row.get("failure_category")
        if category:
            failure_category_counts[category] = failure_category_counts.get(category, 0) + 1
    return {
        "total_cases": total,
        "passed": passed,
        "pass_rate": _rate(passed, total),
        "structure_match_rate": _rate(structure_matches, total),
        "context_regression_rate": _rate(context_regressions, total),
        "memory_measured_cases": len(measured_memory),
        "memory_benefit_rate": _rate(memory_benefits, len(measured_memory)),
        "recovery_false_accept_rate": _rate(false_accepts, total),
        "failure_category_counts": failure_category_counts,
    }


def run_replay_regression(
    cases=None,
    artifact_path=DEFAULT_REPLAY_REGRESSION_ARTIFACT_PATH,
    repo_root=None,
    workspace_root=None,
    timezone_name=DEFAULT_TIMEZONE,
    measure_memory=True,
    write=True,
):
    repo_root = Path(repo_root) if repo_root is not None else _repo_root()
    cases = list(cases) if cases is not None else load_cases()
    driver = ReplayDriver(repo_root=repo_root, workspace_root=workspace_root)
    rows = []
    for case in cases:
        on_result = driver.drive(case)
        off_result = driver.drive(case, feature_flags={"memory": False, "relevant_memory": False}) if measure_memory else None
        rows.append(verify_case(case, on_result, off_result))

    artifact = {
        "schema_version": REPLAY_REGRESSION_SCHEMA_VERSION,
        "artifact_type": "replay-regression-v1",
        "captured_at": _now_in_timezone(timezone_name),
        "runtime": {
            "commit_sha": _git_value(["rev-parse", "HEAD"], cwd=repo_root),
            "branch": _git_value(["branch", "--show-current"], cwd=repo_root),
        },
        "reproducibility": {
            "case_count": len(cases),
            "driver": "recorded",
            "measure_memory": bool(measure_memory),
            "timezone": timezone_name,
        },
        "summary": summarize_rows(rows),
        "rows": rows,
    }
    if write:
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


def load_regression_artifacts(paths):
    return [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]


def summarize_trend(artifacts):
    trend = []
    for artifact in artifacts:
        summary = artifact.get("summary", {})
        trend.append(
            {
                "commit_sha": artifact.get("runtime", {}).get("commit_sha", ""),
                "captured_at": artifact.get("captured_at", ""),
                "pass_rate": summary.get("pass_rate", 0.0),
                "context_regression_rate": summary.get("context_regression_rate", 0.0),
                "memory_benefit_rate": summary.get("memory_benefit_rate", 0.0),
                "recovery_false_accept_rate": summary.get("recovery_false_accept_rate", 0.0),
            }
        )
    return trend


def evaluate_gate(artifact, baseline_artifact=None, max_context_regression_rate=0.0):
    summary = artifact.get("summary", {})
    reasons = []
    if summary.get("recovery_false_accept_rate", 0.0) > 0.0:
        reasons.append("recovery_false_accept_rate > 0")
    if summary.get("context_regression_rate", 0.0) > max_context_regression_rate:
        reasons.append(f"context_regression_rate > {max_context_regression_rate}")
    baseline_pass_rate = 1.0
    if baseline_artifact is not None:
        baseline_pass_rate = baseline_artifact.get("summary", {}).get("pass_rate", 1.0)
    if summary.get("pass_rate", 0.0) < baseline_pass_rate:
        reasons.append("pass_rate below baseline")
    return {"passed": not reasons, "reasons": reasons}
