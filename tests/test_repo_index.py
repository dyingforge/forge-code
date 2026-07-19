import json
import os
import time

from forge_code.contracts.versions import INDEX_SCHEMA_VERSION
from forge_code.features.repo_index import (
    IndexStore,
    RepositoryIndex,
    detect_lang,
    extract_deps,
    extract_symbols,
)


def _write(root, rel, content):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _sample_repo(root):
    _write(root, "pkg/__init__.py", "")
    _write(
        root,
        "pkg/core.py",
        "import os\nfrom pkg import helper\n\nclass Engine:\n    def run(self):\n        return 1\n\ndef boot():\n    return Engine()\n",
    )
    _write(root, "pkg/helper.py", "import json\n\ndef load(data):\n    return json.loads(data)\n")
    _write(root, "web/app.js", "import { load } from './util';\nexport function main() { return load(); }\n")


def test_build_creates_manifest_entries_and_projections(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")

    index = RepositoryIndex.build(tmp_path, store)

    assert index.manifest.schema_version == INDEX_SCHEMA_VERSION
    assert index.manifest.file_count == len(index.entries)
    assert set(index.entries) == {"pkg/__init__.py", "pkg/core.py", "pkg/helper.py", "web/app.js"}
    assert store.manifest_path.exists()
    assert store.entries_path.exists()

    core = index.entries["pkg/core.py"]
    assert core.lang == "python"
    assert {symbol.name for symbol in core.symbols} == {"Engine", "run", "boot"}
    assert "os" in core.deps

    symbols = json.loads(store.symbols_path.read_text(encoding="utf-8"))
    assert "Engine" in symbols
    deps = json.loads(store.deps_path.read_text(encoding="utf-8"))
    assert "pkg" in deps["pkg/core.py"]["internal"]
    assert "os" in deps["pkg/core.py"]["external"]

    tree = json.loads(store.tree_path.read_text(encoding="utf-8"))
    assert "core.py" in tree["pkg"]


def test_load_returns_equivalent_index(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    built = RepositoryIndex.build(tmp_path, store)

    loaded = RepositoryIndex.load(tmp_path, store)

    assert loaded is not None
    assert loaded.manifest.root_content_signature == built.manifest.root_content_signature
    assert set(loaded.entries) == set(built.entries)


def test_load_or_build_reuses_existing_index(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    first = RepositoryIndex.load_or_build(tmp_path, store)
    built_at = first.manifest.built_at

    second = RepositoryIndex.load_or_build(tmp_path, store)

    assert second.manifest.built_at == built_at


def test_load_rejects_schema_mismatch_and_rebuilds(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    RepositoryIndex.build(tmp_path, store)
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = "v0-old"
    store.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert RepositoryIndex.load(tmp_path, store) is None
    rebuilt = RepositoryIndex.load_or_build(tmp_path, store)
    assert rebuilt.manifest.schema_version == INDEX_SCHEMA_VERSION


def test_load_rejects_corrupt_entries(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    RepositoryIndex.build(tmp_path, store)
    store.entries_path.write_text("{not-json", encoding="utf-8")

    assert RepositoryIndex.load(tmp_path, store) is None


def test_consistency_signatures_detect_changes(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    assert index.is_consistent(level="fast")
    assert index.is_consistent(level="full")

    _write(tmp_path, "pkg/helper.py", "import json\n\ndef load(data):\n    return {}\n")

    assert not index.is_consistent(level="full")


def test_ignored_paths_are_excluded(tmp_path):
    _sample_repo(tmp_path)
    _write(tmp_path, ".forge-code/sessions/s.json", "{}")
    _write(tmp_path, "__pycache__/cached.pyc", b"\x00\x01")
    store = IndexStore(tmp_path / ".forge-code" / "index")

    index = RepositoryIndex.build(tmp_path, store)

    assert not any(path.startswith(".forge-code") for path in index.entries)
    assert not any("__pycache__" in path for path in index.entries)


def test_binary_files_are_recorded_without_parsing(tmp_path):
    _write(tmp_path, "assets/blob.bin", b"\x00\x01\x02\x03rubbish")
    store = IndexStore(tmp_path / ".forge-code" / "index")

    index = RepositoryIndex.build(tmp_path, store)

    record = index.entries["assets/blob.bin"]
    assert record.lang == "binary"
    assert record.symbols == []
    assert record.deps == []


def test_extractors_cover_python_and_javascript():
    assert detect_lang("a/b.py") == "python"
    py_symbols = {sym.name for sym in extract_symbols("def foo():\n    pass\nclass Bar:\n    pass\n", "python")}
    assert py_symbols == {"foo", "Bar"}
    assert "os.path" in extract_deps("import os.path\n", "python")

    js_symbols = {sym.name for sym in extract_symbols("export function main() {}\nclass Widget {}\n", "javascript")}
    assert js_symbols == {"main", "Widget"}
    assert "./util" in extract_deps("import { x } from './util';\n", "javascript")


def test_verify_consistency_reports_manual_edit(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    _write(tmp_path, "pkg/helper.py", "import json\n\ndef load(data):\n    return {}\n\ndef dump(data):\n    return json.dumps(data)\n")
    diff = index.verify_consistency(level="fast")

    assert diff.created == []
    assert diff.deleted == []
    assert diff.modified == ["pkg/helper.py"]


def test_reconcile_updates_modified_file_incrementally(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)
    built_at = index.manifest.built_at
    old_digest = index.entries["pkg/helper.py"].digest

    _write(tmp_path, "pkg/helper.py", "import json\n\ndef load(data):\n    return {}\n\ndef dump(data):\n    return json.dumps(data)\n")
    diff = index.reconcile(level="fast")

    assert diff.modified == ["pkg/helper.py"]
    assert index.entries["pkg/helper.py"].digest != old_digest
    assert {symbol.name for symbol in index.entries["pkg/helper.py"].symbols} == {"load", "dump"}
    assert index.manifest.built_at == built_at
    assert index.is_consistent(level="fast")
    assert index.is_consistent(level="full")


def test_reconcile_handles_create_and_delete(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    _write(tmp_path, "pkg/new_mod.py", "def fresh():\n    return 1\n")
    (tmp_path / "web/app.js").unlink()
    diff = index.reconcile(level="fast")

    assert "pkg/new_mod.py" in diff.created
    assert "web/app.js" in diff.deleted
    assert "pkg/new_mod.py" in index.entries
    assert "web/app.js" not in index.entries
    assert index.is_consistent(level="full")


def test_touch_only_reconcile_does_not_report_modified(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)
    path = tmp_path / "pkg/helper.py"
    old_digest = index.entries["pkg/helper.py"].digest
    old_symbols = [symbol.model_dump() for symbol in index.entries["pkg/helper.py"].symbols]

    os.utime(path, (time.time() + 10, time.time() + 10))
    assert not index.is_consistent(level="fast")
    diff = index.verify_consistency(level="fast")
    assert diff.is_empty()

    applied = index.reconcile(level="fast")
    assert applied.is_empty()
    assert index.entries["pkg/helper.py"].digest == old_digest
    assert [symbol.model_dump() for symbol in index.entries["pkg/helper.py"].symbols] == old_symbols
    assert index.is_consistent(level="fast")


def test_apply_changes_event_driven_update(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    _write(tmp_path, "pkg/helper.py", "def load(data):\n    return data\n")
    _write(tmp_path, "pkg/extra.py", "def extra():\n    return 2\n")
    (tmp_path / "web/app.js").unlink()

    diff = index.apply_changes(
        created=["pkg/extra.py"],
        modified=["pkg/helper.py"],
        deleted=["web/app.js"],
    )

    assert set(diff.created) == {"pkg/extra.py"}
    assert set(diff.modified) == {"pkg/helper.py"}
    assert set(diff.deleted) == {"web/app.js"}
    assert "extra" in {symbol.name for symbol in index.entries["pkg/extra.py"].symbols}
    assert index.is_consistent(level="full")


def test_reindex_file_and_rename_migrates_summary(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)
    index.entries["pkg/helper.py"] = index.entries["pkg/helper.py"].model_copy(
        update={"summary": "helper utilities", "summary_digest": index.entries["pkg/helper.py"].digest, "summary_stale": False}
    )
    index.save()

    content = (tmp_path / "pkg/helper.py").read_text(encoding="utf-8")
    (tmp_path / "pkg/helper.py").unlink()
    _write(tmp_path, "pkg/helpers.py", content)

    diff = index.reconcile(level="fast")
    assert "pkg/helper.py" in diff.deleted
    assert "pkg/helpers.py" in diff.created
    assert index.entries["pkg/helpers.py"].summary == "helper utilities"


def test_content_change_marks_summary_stale(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)
    digest = index.entries["pkg/helper.py"].digest
    index.entries["pkg/helper.py"] = index.entries["pkg/helper.py"].model_copy(
        update={"summary": "old summary", "summary_digest": digest, "summary_stale": False}
    )
    index.save()

    _write(tmp_path, "pkg/helper.py", "def load(data):\n    return None\n")
    index.reconcile(level="fast")

    record = index.entries["pkg/helper.py"]
    assert record.summary == "old summary"
    assert record.summary_stale is True


def test_reconcile_updates_stale_git_head(tmp_path, monkeypatch):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    heads = {"value": "a" * 40}
    monkeypatch.setattr("forge_code.features.repo_index._git_head", lambda root: heads["value"])
    monkeypatch.setattr("forge_code.features.repo_index._git_diff_names", lambda root, old, new: [])

    index = RepositoryIndex.build(tmp_path, store)
    assert index.manifest.git_head == "a" * 40
    heads["value"] = "b" * 40

    assert not index.is_consistent(level="fast")
    diff = index.reconcile(level="fast")
    assert diff.is_empty()
    assert index.manifest.git_head == "b" * 40
    assert index.is_consistent(level="fast")


def test_verify_consistency_uses_git_diff_suspects(tmp_path, monkeypatch):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    heads = {"value": "a" * 40}
    monkeypatch.setattr("forge_code.features.repo_index._git_head", lambda root: heads["value"])
    monkeypatch.setattr(
        "forge_code.features.repo_index._git_diff_names",
        lambda root, old, new: ["pkg/helper.py"],
    )

    index = RepositoryIndex.build(tmp_path, store)
    old = index.entries["pkg/helper.py"]
    _write(tmp_path, "pkg/helper.py", "def load(data):\n    return data\n")
    stat = (tmp_path / "pkg/helper.py").stat()
    index.entries["pkg/helper.py"] = old.model_copy(
        update={"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    )
    heads["value"] = "b" * 40

    diff = index.verify_consistency(level="fast")
    assert "pkg/helper.py" in diff.modified


def test_reconcile_noop_when_consistent(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)
    updated_at = index.manifest.updated_at

    diff = index.reconcile(level="fast")

    assert diff.is_empty()
    assert index.manifest.updated_at == updated_at


def test_query_apis_and_overview(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    overview = index.overview_text()
    assert "Repository index:" in overview
    assert "files: 4" in overview
    assert "pkg(" in overview

    tree = index.query_tree(".", depth=2)
    assert "Tree: ." in tree
    assert "[D] pkg/" in tree
    assert "[F] core.py" in tree

    symbols = index.query_symbol("Engine")
    assert "pkg/core.py" in symbols
    assert "class Engine" in symbols

    deps = index.query_deps("pkg/core.py")
    assert "internal: pkg" in deps
    assert "external: os" in deps

    summary = index.query_file_summary("pkg/core.py")
    assert "lang: python" in summary
    assert "summary_stale: no" in summary
    assert "Engine" in summary


def test_runtime_registers_index_tools_and_overview(tmp_path):
    from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext

    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )

    assert agent.repo_index is not None
    assert "index_tree" in agent.tools
    assert "index_symbol" in agent.tools
    prompt = agent.prompt("inspect repo")
    assert "Repository index:" in prompt
    assert "- index_tree(" in prompt

    tree = agent.run_tool("index_tree", {"path": "pkg", "depth": 2})
    assert "[F] core.py" in tree
    assert "Engine" in agent.run_tool("index_symbol", {"name": "Engine"})


def test_runtime_reconcile_and_write_file_update_index(tmp_path):
    from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext

    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )
    assert "pkg/new.py" not in agent.repo_index.entries

    _write(tmp_path, "pkg/helper.py", "def load(data):\n    return data\n")
    agent.prompt("sync")
    assert agent.repo_index.entries["pkg/helper.py"].digest

    agent.run_tool("write_file", {"path": "pkg/new.py", "content": "def fresh():\n    return 1\n"})
    assert "pkg/new.py" in agent.repo_index.entries
    assert "fresh" in {symbol.name for symbol in agent.repo_index.entries["pkg/new.py"].symbols}


def test_repo_index_feature_flag_disables_tools(tmp_path):
    from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext

    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
        feature_flags={"repo_index": False},
    )

    assert agent.repo_index is None
    assert "index_tree" not in agent.tools
    prompt = agent.prompt("hi")
    assert "Repository index:" not in prompt


def test_file_summary_lazy_ensure_and_stale_on_modify(tmp_path):
    _sample_repo(tmp_path)
    store = IndexStore(tmp_path / ".forge-code" / "index")
    index = RepositoryIndex.build(tmp_path, store)

    assert index.get_file_summary("pkg/core.py") is None
    payload = index.ensure_file_summary("pkg/core.py")
    assert payload is not None
    assert payload["summary_stale"] is False
    assert "Engine" in payload["summary"]
    assert index.get_file_summary("pkg/core.py")["summary"] == payload["summary"]

    _write(tmp_path, "pkg/core.py", "def only():\n    return 0\n")
    index.reconcile(level="fast")
    assert index.get_file_summary("pkg/core.py") is None
    assert index.entries["pkg/core.py"].summary_stale is True
    regenerated = index.ensure_file_summary("pkg/core.py")
    assert regenerated is not None
    assert "only" in regenerated["summary"]


def test_read_file_bridges_summary_into_index_and_session(tmp_path):
    from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext

    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )

    agent.run_tool("read_file", {"path": "pkg/helper.py", "start": 1, "end": 20})
    index_summary = agent.repo_index.get_file_summary("pkg/helper.py")
    session_summary = agent.memory.to_dict()["file_summaries"]["pkg/helper.py"]["summary"]
    assert index_summary is not None
    assert index_summary["summary"] == session_summary
    assert "load" in session_summary or "json" in session_summary


def test_reconcile_invalidates_session_summary_and_hydrates_from_index(tmp_path):
    from forge_code import FakeModelClient, Pico, SessionStore, WorkspaceContext

    _sample_repo(tmp_path)
    agent = Pico(
        model_client=FakeModelClient(["<final>ok</final>"]),
        workspace=WorkspaceContext.build(tmp_path),
        session_store=SessionStore(tmp_path / ".forge-code" / "sessions"),
        approval_policy="auto",
    )
    agent.memory.remember_file("pkg/helper.py")
    agent.repo_index.set_file_summary("pkg/helper.py", "stable helper summary")
    agent.memory.set_file_summary("pkg/helper.py", "stable helper summary")
    assert agent.memory.to_dict()["file_summaries"]["pkg/helper.py"]["summary"] == "stable helper summary"

    _write(tmp_path, "pkg/helper.py", "def load(data):\n    return None\n")
    agent._index_reconciled_for_run = False
    agent.ensure_repo_index(force=True)

    assert "pkg/helper.py" not in agent.memory.to_dict()["file_summaries"]
    assert agent.repo_index.get_file_summary("pkg/helper.py") is None

    agent.repo_index.set_file_summary("pkg/helper.py", "fresh after edit")
    agent.memory.remember_file("pkg/helper.py")
    hydrated = agent.hydrate_session_summaries_from_index()
    assert "pkg/helper.py" in hydrated
    assert agent.memory.to_dict()["file_summaries"]["pkg/helper.py"]["summary"] == "fresh after edit"
