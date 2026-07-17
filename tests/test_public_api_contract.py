from pathlib import Path

import forge_code
from forge_code import ForgeCode, Pico, SessionStore, WorkspaceContext, build_agent, build_arg_parser, build_welcome, main


def test_public_api_exports_current_names_only():
    assert ForgeCode is not None
    assert Pico is ForgeCode
    assert SessionStore is not None
    assert WorkspaceContext is not None
    assert callable(build_agent)
    assert callable(build_arg_parser)
    assert callable(build_welcome)
    assert callable(main)
    assert not hasattr(forge_code, "MiniAgent")
    assert "MiniAgent" not in forge_code.__all__


def test_build_agent_returns_pico(tmp_path):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    args = build_arg_parser().parse_args(["--cwd", str(tmp_path), "--approval", "auto"])

    agent = build_agent(args)

    assert isinstance(agent, ForgeCode)


def test_lightweight_package_split_uses_package_paths_without_legacy_shims():
    from forge_code.evaluation.evaluator import BenchmarkEvaluator
    from forge_code.evaluation.metrics import run_context_ablation_v2
    from forge_code.features.memory import LayeredMemory
    from forge_code.providers.clients import FakeModelClient as ProviderFakeModelClient

    assert BenchmarkEvaluator is not None
    assert LayeredMemory is not None
    assert ProviderFakeModelClient is not None
    assert callable(run_context_ablation_v2)
    for legacy_module in ("evaluator.py", "metrics.py", "models.py", "memory.py"):
        assert not (Path("forge_code") / legacy_module).exists()


def test_packaging_discovers_forge_code_subpackages():
    pyproject_text = Path("pyproject.toml").read_text(encoding="utf-8")

    assert "[tool.setuptools.packages.find]" in pyproject_text
    assert 'include = ["forge_code*"]' in pyproject_text
    assert "pydantic" in pyproject_text


def test_contracts_package_is_importable():
    from forge_code.contracts import SESSION_SCHEMA_VERSION, tool_contracts
    from forge_code.validation import validate_tool_call

    assert SESSION_SCHEMA_VERSION == "v2"
    assert "read_file" in tool_contracts()
    assert callable(validate_tool_call)
