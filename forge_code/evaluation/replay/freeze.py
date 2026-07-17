"""冻结 replay 基线 case。

复用 harness regression 的 fixture 与确定性脚本输出，在开启 replay_tape 的情况下
跑一遍当前 runtime，抽取并写出冻结基线到 cases/。基线只在人为决定更新时重跑。
"""

import shutil
import tempfile
from pathlib import Path

from ...providers.clients import FakeModelClient
from ...config import resolve_state_root
from ...runtime import Pico, SessionStore
from ...run_store import RunStore
from ...workspace import WorkspaceContext
from ..evaluator import DEFAULT_BENCHMARK_PATH, _scripted_outputs_for_task, load_benchmark
from .extractor import DEFAULT_CASES_DIR, extract_case, write_case

BASELINE_TASK_IDS = ("readme_intro_locked", "invalid_patch_recovery", "sample_beta_locked")


def _repo_root():
    return Path(__file__).resolve().parents[3]


def _run_and_extract(task, repo_root, workspace_root):
    fixture_source = repo_root / task["fixture_repo"]
    fixture_copy_root = workspace_root / task["id"] / fixture_source.name
    if fixture_copy_root.exists():
        shutil.rmtree(fixture_copy_root)
    fixture_copy_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(fixture_source, fixture_copy_root)

    workspace = WorkspaceContext.build(fixture_copy_root, repo_root_override=fixture_copy_root)
    session_store = SessionStore(resolve_state_root(fixture_copy_root) / "sessions")
    run_store = RunStore(resolve_state_root(fixture_copy_root) / "runs")
    agent = Pico(
        model_client=FakeModelClient(_scripted_outputs_for_task(task)),
        workspace=workspace,
        session_store=session_store,
        run_store=run_store,
        approval_policy="auto",
        max_steps=int(task["step_budget"]),
        allowed_tools=task["allowed_tools"],
        feature_flags={"replay_tape": True},
    )
    agent.ask(task["prompt"])
    return extract_case(
        agent.run_store.run_dir(agent.current_task_state.run_id),
        case_id=f"replay-{task['id']}",
        fixture_repo=task["fixture_repo"],
        repo_root=repo_root,
        setup=task.get("setup"),
        freeze=True,
    )


def freeze_baseline_cases(cases_dir=DEFAULT_CASES_DIR, benchmark_path=None, repo_root=None, task_ids=BASELINE_TASK_IDS):
    repo_root = Path(repo_root) if repo_root is not None else _repo_root()
    benchmark_path = Path(benchmark_path) if benchmark_path is not None else repo_root / DEFAULT_BENCHMARK_PATH
    benchmark = load_benchmark(benchmark_path, repo_root=repo_root)
    tasks = {task["id"]: task for task in benchmark["tasks"]}
    written = []
    workspace_root = Path(tempfile.mkdtemp(prefix="forge-code-replay-freeze-"))
    for task_id in task_ids:
        if task_id not in tasks:
            raise ValueError(f"baseline task id not found in benchmark: {task_id}")
        case = _run_and_extract(tasks[task_id], repo_root, workspace_root)
        written.append(write_case(case, cases_dir=cases_dir))
    return written
