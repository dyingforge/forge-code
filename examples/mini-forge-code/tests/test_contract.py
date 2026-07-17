import subprocess
import sys
from pathlib import Path

import mini_forge_code


def test_mini_forge_code_module_and_public_exports():
    assert mini_forge_code.Pico is not None
    assert mini_forge_code.FakeModelClient is not None
    assert not hasattr(mini_forge_code, "MiniAgent")
    result = subprocess.run([sys.executable, "-m", "mini_forge_code", "--help"], capture_output=True, text=True, check=True)
    assert "Teaching-sized Forge Code agent harness" in result.stdout


def test_readme_main_mapping_points_to_existing_files():
    repo_root = Path(__file__).resolve().parents[3]
    main_files = [
        "forge_code/cli.py",
        "forge_code/runtime.py",
        "forge_code/agent_loop.py",
        "forge_code/context_manager.py",
        "forge_code/providers/clients.py",
        "forge_code/tool_executor.py",
        "forge_code/tools.py",
        "forge_code/task_state.py",
        "forge_code/run_store.py",
        "forge_code/workspace.py",
    ]
    for path in main_files:
        assert (repo_root / path).exists()
