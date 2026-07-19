from forge_code.cli import (
    build_arg_parser,
    format_index_status,
    format_index_verify,
    handle_index_repl,
    main,
    run_index_maintenance,
)
from forge_code.features.repo_index import IndexStore, RepositoryIndex
from forge_code.providers.clients import FakeModelClient
from forge_code.runtime import Pico
from forge_code.session_store import SessionStore
from forge_code.workspace import WorkspaceContext


def _write(root, rel, content):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _sample_repo(root):
    _write(root, "pkg/core.py", "class Engine:\n    def run(self):\n        return 1\n")
    _write(root, "README.md", "demo\n")


def test_arg_parser_accepts_index_flags():
    args = build_arg_parser().parse_args(["--reindex", "--verify-index", "--no-repo-index"])
    assert args.reindex is True
    assert args.verify_index is True
    assert args.no_repo_index is True


def test_run_index_maintenance_reindex_and_verify(tmp_path, capsys):
    _sample_repo(tmp_path)
    args = build_arg_parser().parse_args(["--cwd", str(tmp_path), "--reindex", "--verify-index"])
    workspace = WorkspaceContext.build(tmp_path)

    code, ran = run_index_maintenance(args, workspace)
    captured = capsys.readouterr().out

    assert ran is True
    assert code == 0
    assert "rebuilt" in captured
    assert "consistent: yes" in captured
    assert (tmp_path / ".forge-code" / "index" / "manifest.json").exists()


def test_run_index_maintenance_verify_detects_drift(tmp_path, capsys):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    RepositoryIndex.build(tmp_path, store)
    _write(tmp_path, "pkg/core.py", "def changed():\n    return 2\n")
    args = build_arg_parser().parse_args(["--cwd", str(tmp_path), "--verify-index"])
    workspace = WorkspaceContext.build(tmp_path)

    code, ran = run_index_maintenance(args, workspace)
    captured = capsys.readouterr().out

    assert ran is True
    assert code == 1
    assert "consistent: no" in captured
    assert "modified: pkg/core.py" in captured


def test_main_reindex_exits_without_repl(tmp_path):
    _sample_repo(tmp_path)
    code = main(["--cwd", str(tmp_path), "--reindex"])
    assert code == 0
    assert (tmp_path / ".forge-code" / "index" / "manifest.json").exists()


def test_handle_index_repl_status_rebuild_tree(tmp_path):
    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )

    status = handle_index_repl(agent, "/index")
    assert "Repository index (status):" in status
    assert "files:" in status

    rebuilt = handle_index_repl(agent, "/index rebuild")
    assert "rebuilt" in rebuilt

    tree = handle_index_repl(agent, "/index tree pkg 2")
    assert "Tree: pkg" in tree
    assert "core.py" in tree

    verify = handle_index_repl(agent, "/index verify")
    assert "consistent: yes" in verify

    assert handle_index_repl(agent, "/memory") is None


def test_build_agent_no_repo_index_flag(tmp_path, monkeypatch):
    from forge_code import cli as cli_mod

    _sample_repo(tmp_path)
    monkeypatch.setattr(cli_mod, "_build_model_client", lambda args: FakeModelClient(["<final>ok</final>"]))
    args = build_arg_parser().parse_args(["--cwd", str(tmp_path), "--no-repo-index"])
    agent = cli_mod.build_agent(args)
    assert agent.repo_index is None
    assert "index_tree" not in agent.tools


def test_format_helpers(tmp_path):
    _sample_repo(tmp_path)
    index = RepositoryIndex.build(tmp_path, IndexStore(tmp_path / ".forge-code" / "index"))
    assert "consistent_fast: yes" in format_index_status(index)
    text, code = format_index_verify(index, level="full")
    assert code == 0
    assert "verify (full)" in text
