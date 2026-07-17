"""ReplayDriver：用 case 录制的模型输出重驱动当前 runtime。

驱动源固定为 case.turns 里录制的模型原始输出，因此重放只回归 runtime 行为，不引入
模型不确定性。每次重放都在隔离的 fixture 副本里跑，产出全新的 trace/report/tape 供
verifier（M4）对齐 case 期望。
"""

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ...providers.clients import FakeModelClient
from ...config import resolve_state_root
from ...runtime import Pico, SessionStore
from ...run_store import RunStore
from ...workspace import WorkspaceContext
from ..evaluator import _apply_task_setup
from .extractor import fixture_snapshot_id, validate_case
from .tape import ReplayTape

REPLAY_EXHAUSTED_FINAL = "<final>Replay exhausted: runtime requested more model outputs than recorded.</final>"


def _repo_root():
    return Path(__file__).resolve().parents[3]


class ReplayModelClient(FakeModelClient):
    def __init__(self, outputs):
        super().__init__(outputs)
        self.calls = 0
        self.exhausted = False

    def complete(self, prompt, max_new_tokens, **kwargs):
        self.prompts.append(prompt)
        self.calls += 1
        if not getattr(self, "last_completion_metadata", None):
            self.last_completion_metadata = {}
        if not self.outputs:
            self.exhausted = True
            return REPLAY_EXHAUSTED_FINAL
        return self.outputs.pop(0)


@dataclass
class ReplayResult:
    case_id: str
    run_id: str
    run_dir: Path
    workspace_root: Path
    final_answer: str
    task_state: dict
    report: dict
    tape: ReplayTape
    model_calls: int
    unused_outputs: int
    exhausted: bool
    fixture_drift: bool
    trace: list = field(default_factory=list)


class ReplayDriver:
    def __init__(self, repo_root=None, workspace_root=None):
        self.repo_root = Path(repo_root) if repo_root is not None else _repo_root()
        self.workspace_root = (
            Path(workspace_root) if workspace_root is not None else Path(tempfile.mkdtemp(prefix="forge-code-replay-"))
        )

    def drive(self, case, feature_flags=None):
        validate_case(case)
        fixture_repo = str(case["fixture"].get("fixture_repo", "")).strip()
        if not fixture_repo:
            raise ValueError(f"replay case {case['case_id']} has no fixture_repo to drive")

        fixture_source = self.repo_root / fixture_repo
        if not fixture_source.is_dir():
            raise ValueError(f"fixture repo does not exist: {fixture_repo}")
        fixture_copy_root = self.workspace_root / case["case_id"] / fixture_source.name
        if fixture_copy_root.exists():
            shutil.rmtree(fixture_copy_root)
        fixture_copy_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(fixture_source, fixture_copy_root)

        expected_snapshot = str(case["fixture"].get("snapshot_id", ""))
        fixture_drift = bool(expected_snapshot) and fixture_snapshot_id(fixture_copy_root) != expected_snapshot

        workspace = WorkspaceContext.build(fixture_copy_root, repo_root_override=fixture_copy_root)
        session_store = SessionStore(resolve_state_root(fixture_copy_root) / "sessions")
        run_store = RunStore(resolve_state_root(fixture_copy_root) / "runs")
        client = ReplayModelClient([turn["model_output"] for turn in case["turns"]])
        resolved_flags = {"replay_tape": True}
        if feature_flags:
            resolved_flags.update({str(key): bool(value) for key, value in feature_flags.items()})
            resolved_flags["replay_tape"] = True
        agent = Pico(
            model_client=client,
            workspace=workspace,
            session_store=session_store,
            run_store=run_store,
            approval_policy="auto",
            max_steps=max(1, int(case.get("step_budget", 0) or 1)),
            allowed_tools=case.get("allowed_tools"),
            feature_flags=resolved_flags,
        )
        _apply_task_setup(agent, {"id": case["case_id"], "setup": dict(case.get("setup", {}) or {})}, fixture_copy_root)

        final = agent.ask(case["user_input"])
        run_id = agent.current_task_state.run_id
        run_dir = agent.run_store.run_dir(run_id)
        return ReplayResult(
            case_id=case["case_id"],
            run_id=run_id,
            run_dir=run_dir,
            workspace_root=self.workspace_root,
            final_answer=final,
            task_state=agent.current_task_state.to_dict(),
            report=agent.run_store.load_report(run_id),
            tape=ReplayTape.load(run_dir),
            model_calls=client.calls,
            unused_outputs=len(client.outputs),
            exhausted=client.exhausted,
            fixture_drift=fixture_drift,
            trace=_read_trace(run_dir),
        )


def _read_trace(run_dir):
    trace_path = Path(run_dir) / "trace.jsonl"
    if not trace_path.exists():
        return []
    return [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
