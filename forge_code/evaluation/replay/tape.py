"""Replay tape 读取器。

replay_tape.jsonl 是 M1 新增的未截断录制层，保存用户输入、模型原始输出、
未截断工具结果与交付摘要。当它缺失时降级读 trace.jsonl，但降级模式不含模型
原始输出，因此不可用于驱动重放（drivable=False）。
"""

import json
from dataclasses import dataclass
from pathlib import Path

TAPE_FILE = "replay_tape.jsonl"
TRACE_FILE = "trace.jsonl"


@dataclass
class ReplayTape:
    run_dir: Path
    entries: list
    degraded: bool

    @classmethod
    def load(cls, run_dir):
        run_dir = Path(run_dir)
        tape_path = run_dir / TAPE_FILE
        if tape_path.exists():
            return cls(run_dir=run_dir, entries=_read_jsonl(tape_path), degraded=False)
        trace_path = run_dir / TRACE_FILE
        if trace_path.exists():
            return cls(run_dir=run_dir, entries=_degrade_from_trace(_read_jsonl(trace_path)), degraded=True)
        raise FileNotFoundError(f"no replay tape or trace under {run_dir}")

    @property
    def has_model_outputs(self):
        return any(entry.get("tape_event") == "model_output" and "raw" in entry for entry in self.entries)

    @property
    def drivable(self):
        return not self.degraded and self.has_model_outputs

    def by_event(self, tape_event):
        return [entry for entry in self.entries if entry.get("tape_event") == tape_event]

    def run_started(self):
        events = self.by_event("run_started")
        return events[0] if events else {}

    def user_input(self):
        return self.run_started().get("user_input", "")

    def model_outputs(self):
        return [entry.get("raw", "") for entry in self.by_event("model_output")]

    def tool_events(self):
        return self.by_event("tool_executed")

    def run_finished(self):
        events = self.by_event("run_finished")
        return events[-1] if events else {}

    def final_answer(self):
        return self.run_finished().get("final_answer", "")

    def final_answer_digest(self):
        return self.run_finished().get("final_answer_digest")


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _degrade_from_trace(events):
    entries = []
    for event in events:
        kind = event.get("event")
        if kind == "run_started":
            entries.append(
                {
                    "tape_event": "run_started",
                    "user_input": event.get("user_request", ""),
                    "truncated": True,
                }
            )
        elif kind == "tool_executed":
            entries.append(
                {
                    "tape_event": "tool_executed",
                    "name": event.get("name"),
                    "args": event.get("args"),
                    "result": event.get("result", ""),
                    "result_digest": None,
                    "tool_status": event.get("tool_status"),
                    "security_event_type": event.get("security_event_type"),
                    "truncated": True,
                }
            )
        elif kind == "run_finished":
            entries.append(
                {
                    "tape_event": "run_finished",
                    "status": event.get("status"),
                    "stop_reason": event.get("stop_reason"),
                    "final_answer": event.get("final_answer", ""),
                    "final_answer_digest": None,
                }
            )
    return entries
