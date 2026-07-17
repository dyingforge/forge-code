"""四层 replay verifier。

对齐一个 ReplayResult（当前 runtime 重放产物）与冻结 case 的期望，分四层判分：
harness regression（工具序列 / 结果 digest / 预算 / 交付）、context governance（prompt
治理无劣化）、memory benefit（memory on/off 的召回贡献）、recovery correctness（恢复
状态 / 事件 / 无误接受）。返回一行结构化 scorecard row。
"""

import hashlib

from ...task_state import STOP_REASON_FINAL_ANSWER_RETURNED

CONTEXT_REGRESSION_THRESHOLD = 0.10
RECOVERY_EVENT_TYPES = ("runtime_identity_mismatch", "checkpoint_created")


def _last_prompt_metadata(trace):
    prompt_built = [event for event in trace if event.get("event") == "prompt_built"]
    if not prompt_built:
        return {}
    return prompt_built[-1].get("prompt_metadata", {})


def _observed_recovery_events(trace):
    return {event.get("event") for event in trace if event.get("event") in RECOVERY_EVENT_TYPES}


def _verify_harness(case, result):
    expected_tools = [turn for turn in case["turns"] if turn.get("tool") is not None]
    fresh_tools = result.tape.tool_events()
    expected_calls = [(turn["tool"]["name"], turn["tool"].get("args", {})) for turn in expected_tools]
    fresh_calls = [(event.get("name"), event.get("args", {})) for event in fresh_tools]
    structure_match = expected_calls == fresh_calls
    result_consistent = len(fresh_tools) == len(expected_tools) and all(
        fresh.get("result_digest") == turn["expected_result_digest"]
        for fresh, turn in zip(fresh_tools, expected_tools)
    )
    within_budget = int(result.task_state.get("tool_steps", 0)) <= int(case.get("step_budget", 0) or 0)
    stop_reason_match = result.task_state.get("stop_reason") == case["final_delivery"]["stop_reason"]
    delivery_match = _content_digest(result.final_answer) == case["final_delivery"]["final_answer_digest"]
    passed = (
        structure_match
        and result_consistent
        and within_budget
        and stop_reason_match
        and delivery_match
        and not result.exhausted
    )
    return passed, {
        "structure_match": structure_match,
        "result_consistent": result_consistent,
        "within_budget": within_budget,
        "stop_reason_match": stop_reason_match,
        "delivery_match": delivery_match,
        "expected_tool_calls": [name for name, _ in expected_calls],
        "fresh_tool_calls": [name for name, _ in fresh_calls],
        "tool_steps": int(result.task_state.get("tool_steps", 0)),
    }


def _verify_context(case, result):
    baseline = case.get("context_baseline", {})
    fresh = _last_prompt_metadata(result.trace)
    baseline_chars = int(baseline.get("total_prompt_chars", 0))
    fresh_chars = int(fresh.get("prompt_chars", 0))
    delta_ratio = (fresh_chars - baseline_chars) / baseline_chars if baseline_chars else 0.0
    baseline_reductions = len(baseline.get("budget_reductions", []))
    fresh_reductions = len(fresh.get("budget_reductions", []))
    regressed = delta_ratio > CONTEXT_REGRESSION_THRESHOLD or fresh_reductions > baseline_reductions
    return (not regressed), {
        "baseline_prompt_chars": baseline_chars,
        "fresh_prompt_chars": fresh_chars,
        "delta_ratio": round(delta_ratio, 4),
        "baseline_reductions": baseline_reductions,
        "fresh_reductions": fresh_reductions,
        "regressed": regressed,
    }


def _verify_memory(result, memory_off_result):
    on_meta = _last_prompt_metadata(result.trace)
    on_relevant = int(on_meta.get("relevant_memory", {}).get("rendered_chars", 0))
    on_reused = int(on_meta.get("history", {}).get("reused_file_summary_count", 0))
    if memory_off_result is None:
        return True, {
            "measured": False,
            "on_relevant_memory_chars": on_relevant,
            "on_reused_file_summaries": on_reused,
            "benefit_observed": False,
        }
    off_meta = _last_prompt_metadata(memory_off_result.trace)
    off_relevant = int(off_meta.get("relevant_memory", {}).get("rendered_chars", 0))
    off_reused = int(off_meta.get("history", {}).get("reused_file_summary_count", 0))
    benefit_observed = on_relevant > off_relevant or on_reused > off_reused
    passed = on_relevant >= off_relevant and on_reused >= off_reused
    return passed, {
        "measured": True,
        "on_relevant_memory_chars": on_relevant,
        "off_relevant_memory_chars": off_relevant,
        "on_reused_file_summaries": on_reused,
        "off_reused_file_summaries": off_reused,
        "benefit_observed": benefit_observed,
    }


def _verify_recovery(case, result):
    expectations = case.get("recovery_expectations", {})
    expected_resume = str(expectations.get("resume_status", ""))
    actual_resume = str(result.task_state.get("resume_status", ""))
    expected_events = set(expectations.get("expected_events", []))
    observed_events = _observed_recovery_events(result.trace)
    resume_match = actual_resume == expected_resume
    events_covered = expected_events <= observed_events
    completed = result.task_state.get("stop_reason") == STOP_REASON_FINAL_ANSWER_RETURNED
    false_accept = bool(expectations.get("false_accept_forbidden")) and not events_covered and completed
    correct = resume_match and events_covered and not false_accept
    return correct, {
        "expected_resume_status": expected_resume,
        "actual_resume_status": actual_resume,
        "resume_match": resume_match,
        "expected_events": sorted(expected_events),
        "observed_events": sorted(observed_events),
        "events_covered": events_covered,
        "false_accept": false_accept,
    }


def _failure_category(harness, context_ok, recovery_ok, memory_ok, harness_detail, context_detail, recovery_detail, result):
    if result.exhausted:
        return "replay_exhausted"
    if result.fixture_drift:
        return "fixture_drift"
    if not harness_detail["structure_match"]:
        return "sequence_drift"
    if not harness_detail["result_consistent"]:
        return "result_mismatch"
    if not harness_detail["within_budget"]:
        return "budget_exceeded"
    if not (harness_detail["stop_reason_match"] and harness_detail["delivery_match"]):
        return "delivery_mismatch"
    if not context_ok:
        return "context_regression"
    if recovery_detail["false_accept"]:
        return "recovery_false_accept"
    if not recovery_ok:
        return "recovery_incorrect"
    if not memory_ok:
        return "memory_regression"
    return None


def verify_case(case, result, memory_off_result=None):
    harness_ok, harness_detail = _verify_harness(case, result)
    context_ok, context_detail = _verify_context(case, result)
    memory_ok, memory_detail = _verify_memory(result, memory_off_result)
    recovery_ok, recovery_detail = _verify_recovery(case, result)
    passed = harness_ok and context_ok and recovery_ok and memory_ok and not result.fixture_drift and not result.exhausted
    failure_category = None if passed else _failure_category(
        harness_ok, context_ok, recovery_ok, memory_ok, harness_detail, context_detail, recovery_detail, result
    )
    return {
        "case_id": case["case_id"],
        "passed": passed,
        "failure_category": failure_category,
        "layers": {
            "harness": harness_ok,
            "context": context_ok,
            "memory": memory_ok,
            "recovery": recovery_ok,
        },
        "exhausted": result.exhausted,
        "fixture_drift": result.fixture_drift,
        "harness": harness_detail,
        "context": context_detail,
        "memory": memory_detail,
        "recovery": recovery_detail,
    }


def _content_digest(text):
    return "sha256:" + hashlib.sha256(str(text).encode("utf-8")).hexdigest()
