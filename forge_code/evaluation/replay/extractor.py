"""历史 run 工件 → ReplayCase 抽取。

从一个 run 目录（含 replay_tape.jsonl / trace.jsonl / report.json）提炼出冻结基线：
用户输入、逐轮模型原始输出、工具序列与期望结果 digest、恢复期望、上下文治理基线
与最终交付。冻结模式会抹掉与环境相关的易变字段，保证 cases/ 下 JSON 在 git 中稳定。
"""

import hashlib
import json
from pathlib import Path

from .tape import ReplayTape

REPLAY_CASE_SCHEMA_VERSION = 1
DEFAULT_CASES_DIR = Path(__file__).resolve().parent / "cases"
RECOVERY_EVENT_TYPES = ("runtime_identity_mismatch", "checkpoint_created")
VOLATILE_RUNTIME_IDENTITY_FIELDS = ("cwd", "session_id", "workspace_fingerprint", "model")


def fixture_snapshot_id(fixture_root):
    fixture_root = Path(fixture_root)
    sha = hashlib.sha256()
    for path in sorted((item for item in fixture_root.rglob("*") if item.is_file()), key=lambda item: str(item.relative_to(fixture_root))):
        sha.update(str(path.relative_to(fixture_root)).encode("utf-8"))
        sha.update(b"\0")
        sha.update(path.read_bytes())
        sha.update(b"\0")
    return "sha256:" + sha.hexdigest()


def _read_trace(run_dir):
    trace_path = Path(run_dir) / "trace.jsonl"
    if not trace_path.exists():
        return []
    return [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_report(run_dir):
    report_path = Path(run_dir) / "report.json"
    if not report_path.exists():
        return {}
    return json.loads(report_path.read_text(encoding="utf-8"))


def _build_turns(tape):
    tool_by_attempt = {}
    for event in tape.tool_events():
        attempt = event.get("attempt")
        tool_by_attempt.setdefault(attempt, event)
    turns = []
    for index, entry in enumerate(tape.by_event("model_output")):
        attempt = entry.get("attempt")
        turn = {
            "step": index + 1,
            "attempt": attempt,
            "parsed_kind": entry.get("parsed_kind"),
            "model_output": entry.get("raw", ""),
            "tool": None,
            "expected_tool_status": None,
            "expected_result_digest": None,
            "security_event_type": None,
        }
        tool_event = tool_by_attempt.get(attempt)
        if tool_event is not None:
            turn["tool"] = {"name": tool_event.get("name"), "args": tool_event.get("args", {})}
            turn["expected_tool_status"] = tool_event.get("tool_status")
            turn["expected_result_digest"] = tool_event.get("result_digest")
            turn["security_event_type"] = tool_event.get("security_event_type")
        turns.append(turn)
    return turns


def _recovery_expectations(trace, tape, report):
    checkpoint_triggers = [event.get("trigger") for event in trace if event.get("event") == "checkpoint_created"]
    expected_events = sorted({event.get("event") for event in trace if event.get("event") in RECOVERY_EVENT_TYPES})
    resume_status = (
        tape.run_started().get("resume_status")
        or report.get("resume_status")
        or ""
    )
    return {
        "resume_status": resume_status,
        "expected_events": expected_events,
        "checkpoint_triggers": checkpoint_triggers,
        "false_accept_forbidden": True,
    }


def _context_baseline(trace):
    prompt_built = [event for event in trace if event.get("event") == "prompt_built"]
    if not prompt_built:
        return {"prompt_count": 0, "total_prompt_chars": 0, "budget_reductions": [], "sections": {}}
    last = prompt_built[-1].get("prompt_metadata", {})
    sections = last.get("sections", {})
    return {
        "prompt_count": len(prompt_built),
        "total_prompt_chars": int(last.get("prompt_chars", 0)),
        "budget_reductions": list(last.get("budget_reductions", [])),
        "sections": {name: int(meta.get("rendered_chars", 0)) for name, meta in sections.items()},
    }


def extract_case(
    run_dir,
    case_id,
    *,
    fixture_repo=None,
    repo_root=None,
    setup=None,
    source_run_id=None,
    freeze=False,
):
    run_dir = Path(run_dir)
    tape = ReplayTape.load(run_dir)
    if not tape.drivable:
        raise ValueError(f"run {run_dir} tape is not drivable (missing model outputs); enable the replay_tape flag when recording")

    trace = _read_trace(run_dir)
    report = _read_report(run_dir)
    started = tape.run_started()

    snapshot_id = ""
    if fixture_repo is not None and repo_root is not None:
        fixture_root = Path(repo_root) / str(fixture_repo)
        if fixture_root.is_dir():
            snapshot_id = fixture_snapshot_id(fixture_root)

    finished = tape.run_finished()
    case = {
        "schema_version": REPLAY_CASE_SCHEMA_VERSION,
        "case_id": str(case_id),
        "source_run_id": str(source_run_id or run_dir.name),
        "captured_at": str(finished.get("created_at") or started.get("created_at") or ""),
        "runtime_identity": dict(started.get("runtime_identity", {}) or {}),
        "user_input": tape.user_input(),
        "fixture": {"fixture_repo": str(fixture_repo or ""), "snapshot_id": snapshot_id},
        "setup": dict(setup or {}),
        "allowed_tools": started.get("allowed_tools"),
        "step_budget": int(started.get("max_steps", 0) or 0),
        "turns": _build_turns(tape),
        "recovery_expectations": _recovery_expectations(trace, tape, report),
        "context_baseline": _context_baseline(trace),
        "final_delivery": {
            "stop_reason": finished.get("stop_reason", ""),
            "final_answer_digest": finished.get("final_answer_digest"),
        },
    }
    validate_case(case)
    if freeze:
        return normalize_for_freeze(case)
    return case


def normalize_for_freeze(case):
    frozen = dict(case)
    frozen["source_run_id"] = ""
    frozen["captured_at"] = ""
    runtime_identity = dict(frozen.get("runtime_identity", {}) or {})
    for field in VOLATILE_RUNTIME_IDENTITY_FIELDS:
        if field in runtime_identity:
            runtime_identity[field] = ""
    frozen["runtime_identity"] = runtime_identity
    return frozen


def validate_case(case):
    if not isinstance(case, dict):
        raise ValueError("replay case must be a mapping")
    if int(case.get("schema_version", 0)) != REPLAY_CASE_SCHEMA_VERSION:
        raise ValueError("unsupported replay case schema_version")
    for key in ("case_id", "user_input", "turns", "recovery_expectations", "context_baseline", "final_delivery"):
        if key not in case:
            raise ValueError(f"replay case missing required key: {key}")
    turns = case["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("replay case turns must be a non-empty list")
    if not any(turn.get("parsed_kind") == "final" for turn in turns):
        raise ValueError("replay case must contain a final delivery turn")
    for turn in turns:
        if not str(turn.get("model_output", "")):
            raise ValueError("replay case turn missing model_output")
        if turn.get("tool") is not None and turn.get("expected_result_digest") is None:
            raise ValueError("replay case tool turn missing expected_result_digest")
    return case


def write_case(case, cases_dir=DEFAULT_CASES_DIR):
    validate_case(case)
    cases_dir = Path(cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)
    path = cases_dir / f"{case['case_id']}.json"
    path.write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_case(path):
    case = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_case(case)
    return case


def load_cases(cases_dir=DEFAULT_CASES_DIR):
    cases_dir = Path(cases_dir)
    if not cases_dir.is_dir():
        return []
    return [load_case(path) for path in sorted(cases_dir.glob("*.json"))]
