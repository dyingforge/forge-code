import json
import tempfile
from pathlib import Path

from .contracts.artifacts import Report, TapeEntry, TraceEvent
from .task_state import TaskState


def _run_id(value):
    if hasattr(value, "run_id"):
        return value.run_id
    return str(value)


class RunStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id):
        return self.root / _run_id(run_id)

    def task_state_path(self, run_id):
        return self.run_dir(run_id) / "task_state.json"

    def trace_path(self, run_id):
        return self.run_dir(run_id) / "trace.jsonl"

    def replay_tape_path(self, run_id):
        return self.run_dir(run_id) / "replay_tape.jsonl"

    def report_path(self, run_id):
        return self.run_dir(run_id) / "report.json"

    def start_run(self, task_state):
        run_dir = self.run_dir(task_state)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.write_task_state(task_state)
        return run_dir

    def write_task_state(self, task_state):
        path = self.task_state_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        validated = TaskState.model_validate(task_state.to_dict() if hasattr(task_state, "to_dict") else task_state)
        self._write_json_atomic(path, validated.model_dump())
        return path

    def append_trace(self, task_state, event):
        path = self.trace_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = TraceEvent.model_validate(event).model_dump(exclude_defaults=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=True))
            handle.write("\n")
        return path

    def append_tape(self, task_state, entry):
        path = self.replay_tape_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = TapeEntry.model_validate(entry).model_dump(exclude_defaults=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=True))
            handle.write("\n")
        return path

    def load_tape(self, run_id):
        path = self.replay_tape_path(run_id)
        if not path.exists():
            return []
        return [
            TapeEntry.model_validate_json(line).model_dump(exclude_defaults=True)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def write_report(self, task_state, report):
        path = self.report_path(task_state)
        path.parent.mkdir(parents=True, exist_ok=True)
        validated = Report.model_validate(report)
        self._write_json_atomic(path, validated.model_dump())
        return path

    def load_task_state(self, task_id):
        return TaskState.model_validate_json(self.task_state_path(task_id).read_text(encoding="utf-8")).model_dump()

    def load_report(self, task_id):
        return Report.model_validate_json(self.report_path(task_id).read_text(encoding="utf-8")).model_dump()

    def _write_json_atomic(self, path, payload):
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=str(path.parent),
            prefix=path.name + ".",
            suffix=".tmp",
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temp_name = handle.name
        Path(temp_name).replace(path)
