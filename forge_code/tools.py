import shutil
import subprocess
import textwrap
from functools import partial

from .contracts.tools import TOOL_ARG_MODELS, legal_tool_names, tool_contracts
from .validation.input_validator import validate_tool_call
from .workspace import IGNORED_PATH_NAMES

TOOL_EXAMPLES = {
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
    "index_tree": '<tool>{"name":"index_tree","args":{"path":".","depth":2}}</tool>',
    "index_symbol": '<tool>{"name":"index_symbol","args":{"name":"Engine"}}</tool>',
    "index_deps": '<tool>{"name":"index_deps","args":{"path":"pkg/core.py"}}</tool>',
    "file_summary": '<tool>{"name":"file_summary","args":{"path":"pkg/core.py"}}</tool>',
}

INDEX_TOOL_NAMES = ("index_tree", "index_symbol", "index_deps", "file_summary")


def build_tool_registry(context):
    contracts = tool_contracts()
    tools = {}
    for name, runner in _TOOL_RUNNERS.items():
        contract = contracts[name]
        tools[name] = {
            "schema": contract.json_schema(),
            "risky": contract.risky,
            "description": contract.description,
            "args_model": contract.args_model,
            "contract": contract,
            "run": partial(runner, context, _validated=True),
        }
    if context.depth < context.max_depth:
        contract = contracts["delegate"]
        tools["delegate"] = {
            "schema": contract.json_schema(),
            "risky": contract.risky,
            "description": contract.description,
            "args_model": contract.args_model,
            "contract": contract,
            "run": partial(tool_delegate, context, _validated=True),
        }
    if getattr(context, "repo_index", None) is not None:
        for name in INDEX_TOOL_NAMES:
            contract = contracts[name]
            tools[name] = {
                "schema": contract.json_schema(),
                "risky": contract.risky,
                "description": contract.description,
                "args_model": contract.args_model,
                "contract": contract,
                "run": partial(_INDEX_TOOL_RUNNERS[name], context, _validated=True),
            }
    return tools


def tool_example(name):
    return TOOL_EXAMPLES.get(name, "")


def validate_tool(context, name, args):
    validate_tool_call(name, args, context=context)


def tool_list_files(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("list_files", args, context=context).args.model_dump()
    path = context.path(data.get("path", "."))
    entries = [
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        if item.name not in IGNORED_PATH_NAMES
    ]
    lines = []
    for entry in entries[:200]:
        kind = "[D]" if entry.is_dir() else "[F]"
        lines.append(f"{kind} {entry.relative_to(context.root)}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("read_file", args, context=context).args.model_dump()
    path = context.path(data["path"])
    start = data["start"]
    end = data["end"]
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))
    return f"# {path.relative_to(context.root)}\n{body}"


def tool_search(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("search", args, context=context).args.model_dump()
    pattern = data["pattern"].strip()
    path = context.path(data.get("path", "."))
    if shutil.which("rg"):
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=context.root,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"
    matches = []
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(context.root).parts)
    ]
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.lower() in line.lower():
                matches.append(f"{file_path.relative_to(context.root)}:{number}:{line}")
                if len(matches) >= 200:
                    return "\n".join(matches)
    return "\n".join(matches) or "(no matches)"


def tool_run_shell(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("run_shell", args, context=context).args.model_dump()
    command = data["command"].strip()
    timeout = data["timeout"]
    result = subprocess.run(
        command,
        cwd=context.root,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=context.shell_env(),
    )
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("write_file", args, context=context).args.model_dump()
    path = context.path(data["path"])
    content = str(data["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"wrote {path.relative_to(context.root)} ({len(content)} chars)"


def tool_patch_file(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("patch_file", args, context=context).args.model_dump()
    path = context.path(data["path"])
    old_text = data["old_text"]
    new_text = data["new_text"]
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(old_text, str(new_text), 1), encoding="utf-8")
    return f"patched {path.relative_to(context.root)}"


def tool_delegate(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("delegate", args, context=context).args.model_dump()
    return context.spawn_delegate(data)


def _require_repo_index(context):
    index = getattr(context, "repo_index", None)
    if index is None:
        raise ValueError("repository index is unavailable")
    return index


def tool_index_tree(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("index_tree", args, context=context).args.model_dump()
    return _require_repo_index(context).query_tree(path=data.get("path", "."), depth=data.get("depth", 2))


def tool_index_symbol(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("index_symbol", args, context=context).args.model_dump()
    return _require_repo_index(context).query_symbol(name=data["name"])


def tool_index_deps(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("index_deps", args, context=context).args.model_dump()
    return _require_repo_index(context).query_deps(path=data["path"])


def tool_file_summary(context, args, _validated=False):
    data = dict(args) if _validated else validate_tool_call("file_summary", args, context=context).args.model_dump()
    return _require_repo_index(context).query_file_summary(path=data["path"])


_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
}

_INDEX_TOOL_RUNNERS = {
    "index_tree": tool_index_tree,
    "index_symbol": tool_index_symbol,
    "index_deps": tool_index_deps,
    "file_summary": tool_file_summary,
}

__all__ = [
    "INDEX_TOOL_NAMES",
    "TOOL_ARG_MODELS",
    "TOOL_EXAMPLES",
    "build_tool_registry",
    "legal_tool_names",
    "tool_delegate",
    "tool_example",
    "tool_file_summary",
    "tool_index_deps",
    "tool_index_symbol",
    "tool_index_tree",
    "tool_list_files",
    "tool_patch_file",
    "tool_read_file",
    "tool_run_shell",
    "tool_search",
    "tool_write_file",
    "validate_tool",
]
