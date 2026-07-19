"""命令行入口。

这个模块负责把“用户怎么启动 Forge Code”翻译成 runtime 能理解的对象：
解析参数、挑模型后端、构建工作区快照、恢复或新建 session，
最后进入 one-shot 或交互式循环。
"""

import argparse
import os
import shutil
import sys
import textwrap

from .config import load_project_env, provider_env, resolve_state_root
from .features.repo_index import RepositoryIndex
from .providers.clients import AnthropicCompatibleModelClient, OllamaModelClient, OpenAICompatibleModelClient
from .runtime import ForgeCode, SessionStore
from .workspace import WorkspaceContext, middle

DEFAULT_SECRET_ENV_NAMES = (
    "FORGE_CODE_OPENAI_API_KEY",
    "PICO_OPENAI_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_API_TOKEN",
    "FORGE_CODE_ANTHROPIC_API_KEY",
    "PICO_ANTHROPIC_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "FORGE_CODE_DEEPSEEK_API_KEY",
    "PICO_DEEPSEEK_API_KEY",
    "DEEPSEEK_API_KEY",
    "FORGE_CODE_RIGHT_CODES_API_KEY",
    "PICO_RIGHT_CODES_API_KEY",
    "RIGHT_CODES_API_KEY",
    "GITHUB_PAT",
    "GH_PAT",
)

WELCOME_ART = (
    "        /\\___/\\\\",
    "       (  o o  )",
    "       /   ^   \\\\",
    "      /|       |\\\\",
)
WELCOME_NAME = "Forge Code"
WELCOME_SUBTITLE = "local coding agent"
WELCOME_STATUS = "calm shell, ready for work"
HELP_DETAILS = textwrap.dedent(
    """\
    Commands:
    /help    Show this help message.
    /memory  Show the agent's distilled working memory.
    /session Show the path to the saved session file.
    /index   Show repository index status (status|rebuild|verify|tree).
    /reset   Clear the current session history and memory.
    /exit    Exit the agent.
    """
).strip()


DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OPENAI_MODEL = "gpt-5.4"
DEFAULT_OPENAI_BASE_URL = "https://www.right.codes/codex/v1"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
DEFAULT_ANTHROPIC_BASE_URL = "https://www.right.codes/claude/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/anthropic"
DEFAULT_PROVIDER = "deepseek"
PROVIDER_CHOICES = ("ollama", "openai", "anthropic", "deepseek")
SECRET_ENV_NAMES_VAR = "FORGE_CODE_SECRET_ENV_NAMES"
LEGACY_SECRET_ENV_NAMES_VAR = "PICO_SECRET_ENV_NAMES"


def _effective_provider(args):
    # Provider 选择优先级：
    # 1. 用户显式传入 --provider
    # 2. 项目 .env / shell 里的 FORGE_CODE_PROVIDER / PICO_PROVIDER
    # 3. 代码里的默认 provider
    provider = getattr(args, "provider", None) or provider_env(
        "FORGE_CODE_PROVIDER", ("PICO_PROVIDER",), default=DEFAULT_PROVIDER
    )
    if provider not in PROVIDER_CHOICES:
        choices = ", ".join(PROVIDER_CHOICES)
        raise ValueError(f"unknown provider: {provider}. expected one of: {choices}")
    return provider


def _effective_model(args, provider):
    # 模型选择优先级：
    # 1. 用户显式传入 --model
    # 2. provider 对应的环境变量
    # 3. 代码里的默认值
    explicit_model = getattr(args, "model", None)
    if explicit_model:
        return explicit_model
    if provider == "openai":
        model = provider_env("FORGE_CODE_OPENAI_MODEL", ("PICO_OPENAI_MODEL", "OPENAI_MODEL"))
        if model:
            return model
        return DEFAULT_OPENAI_MODEL
    if provider == "anthropic":
        model = provider_env("FORGE_CODE_ANTHROPIC_MODEL", ("PICO_ANTHROPIC_MODEL", "ANTHROPIC_MODEL"))
        if model:
            return model
        return DEFAULT_ANTHROPIC_MODEL
    if provider == "deepseek":
        model = provider_env("FORGE_CODE_DEEPSEEK_MODEL", ("PICO_DEEPSEEK_MODEL", "DEEPSEEK_MODEL"))
        if model:
            return model
        return DEFAULT_DEEPSEEK_MODEL
    return DEFAULT_OLLAMA_MODEL


def _configured_secret_names(args):
    configured_secret_names = set(DEFAULT_SECRET_ENV_NAMES)
    configured_secret_names.update(str(name).upper() for name in args.secret_env_names)
    for var_name in (SECRET_ENV_NAMES_VAR, LEGACY_SECRET_ENV_NAMES_VAR):
        extra_names = os.environ.get(var_name, "")
        if extra_names.strip():
            configured_secret_names.update(
                item.strip().upper()
                for item in extra_names.split(",")
                if item.strip()
            )
    return sorted(configured_secret_names)


def _build_model_client(args):
    provider = _effective_provider(args)
    # CLI 只负责把 provider 选择翻译成具体 client。
    # 真正的提示词格式、缓存支持、HTTP 协议差异，都封装在 models.py 里。
    if provider == "openai":
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or provider_env("FORGE_CODE_OPENAI_API_BASE", ("PICO_OPENAI_API_BASE", "OPENAI_API_BASE"), DEFAULT_OPENAI_BASE_URL)
        api_key = provider_env(
            "FORGE_CODE_OPENAI_API_KEY",
            ("PICO_OPENAI_API_KEY", "OPENAI_API_KEY", "FORGE_CODE_RIGHT_CODES_API_KEY", "PICO_RIGHT_CODES_API_KEY", "RIGHT_CODES_API_KEY", "FORGE_CODE_ANTHROPIC_API_KEY", "PICO_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
        )
        return OpenAICompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )
    if provider == "anthropic":
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or provider_env("FORGE_CODE_ANTHROPIC_API_BASE", ("PICO_ANTHROPIC_API_BASE", "ANTHROPIC_API_BASE"), DEFAULT_ANTHROPIC_BASE_URL)
        api_key = provider_env(
            "FORGE_CODE_ANTHROPIC_API_KEY",
            ("PICO_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY", "FORGE_CODE_RIGHT_CODES_API_KEY", "PICO_RIGHT_CODES_API_KEY", "RIGHT_CODES_API_KEY", "FORGE_CODE_OPENAI_API_KEY", "PICO_OPENAI_API_KEY", "OPENAI_API_KEY"),
        )
        return AnthropicCompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )
    if provider == "deepseek":
        model = _effective_model(args, provider)
        base_url = getattr(args, "base_url", None) or provider_env("FORGE_CODE_DEEPSEEK_API_BASE", ("PICO_DEEPSEEK_API_BASE", "DEEPSEEK_API_BASE"), DEFAULT_DEEPSEEK_BASE_URL)
        api_key = provider_env("FORGE_CODE_DEEPSEEK_API_KEY", ("PICO_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"))
        return AnthropicCompatibleModelClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=args.temperature,
            timeout=getattr(args, "openai_timeout", getattr(args, "ollama_timeout", 300)),
        )

    model = _effective_model(args, provider)
    host = getattr(args, "host", DEFAULT_OLLAMA_HOST)
    return OllamaModelClient(
        model=model,
        host=host,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.ollama_timeout,
    )


def build_welcome(agent, model, host):
    width = max(68, min(shutil.get_terminal_size((80, 20)).columns, 84))
    inner = width - 4
    gap = 3
    left_width = (inner - gap) // 2
    right_width = inner - gap - left_width

    def row(text):
        body = middle(text, width - 4)
        return f"| {body.ljust(width - 4)} |"

    def divider(char="-"):
        return "+" + char * (width - 2) + "+"

    def center(text):
        body = middle(text, inner)
        return f"| {body.center(inner)} |"

    def cell(label, value, size):
        body = middle(f"{label:<9} {value}", size)
        return body.ljust(size)

    def pair(left_label, left_value, right_label, right_value):
        left = cell(left_label, left_value, left_width)
        right = cell(right_label, right_value, right_width)
        return f"| {left}{' ' * gap}{right} |"

    line = divider("=")
    rows = [center(text) for text in WELCOME_ART]
    rows.extend(
        [
            center(WELCOME_NAME),
            center(WELCOME_SUBTITLE),
            center(WELCOME_STATUS),
            divider("-"),
            row(""),
            row("WORKSPACE  " + middle(agent.workspace.cwd, inner - 11)),
            pair("MODEL", model, "BRANCH", agent.workspace.branch),
            pair("APPROVAL", agent.approval_policy, "SESSION", agent.session["id"]),
            row(""),
        ]
    )
    return "\n".join([line, *rows, line])


def _feature_flags_from_args(args):
    flags = {}
    if getattr(args, "no_repo_index", False):
        flags["repo_index"] = False
    return flags or None


def format_index_status(index, *, action="status"):
    if index is None:
        return "Repository index: unavailable"
    fast_ok = index.is_consistent(level="fast")
    head = index.manifest.git_head[:12] if index.manifest.git_head else "-"
    return "\n".join(
        [
            f"Repository index ({action}):",
            f"- schema: {index.manifest.schema_version}",
            f"- files: {index.manifest.file_count}",
            f"- git_head: {head}",
            f"- consistent_fast: {'yes' if fast_ok else 'no'}",
            f"- built_at: {index.manifest.built_at or '-'}",
            f"- updated_at: {index.manifest.updated_at or '-'}",
            f"- store: {index.store.root}",
        ]
    )


def format_index_verify(index, level="fast"):
    if index is None:
        return "Repository index: unavailable", 1
    level = "full" if str(level).strip().lower() == "full" else "fast"
    diff = index.verify_consistency(level=level)
    lines = [
        f"Repository index verify ({level}):",
        f"- consistent: {'yes' if diff.is_empty() else 'no'}",
        f"- created: {len(diff.created)}",
        f"- modified: {len(diff.modified)}",
        f"- deleted: {len(diff.deleted)}",
    ]
    for label, paths in (("created", diff.created), ("modified", diff.modified), ("deleted", diff.deleted)):
        for path in paths[:20]:
            lines.append(f"  - {label}: {path}")
        if len(paths) > 20:
            lines.append(f"  - {label}: ...(+{len(paths) - 20})")
    return "\n".join(lines), (0 if diff.is_empty() else 1)


def handle_index_repl(agent, user_input):
    text = str(user_input or "").strip()
    if text != "/index" and not text.startswith("/index "):
        return None
    parts = text.split()
    action = parts[1] if len(parts) > 1 else "status"
    if agent.repo_index is None and action not in {"rebuild", "status"}:
        return "Repository index: disabled (start without --no-repo-index)"
    if action in {"status", "stat"}:
        if agent.repo_index is None:
            return "Repository index: disabled"
        agent.ensure_repo_index()
        return format_index_status(agent.repo_index, action="status")
    if action in {"rebuild", "reindex"}:
        agent.feature_flags["repo_index"] = True
        index = RepositoryIndex.build(agent.root)
        agent.repo_index = index
        agent.tools = agent._apply_tool_allowlist(agent.build_tools())
        agent._apply_prefix_state(agent.build_prefix())
        agent._index_reconciled_for_run = True
        return format_index_status(index, action="rebuilt")
    if action == "verify":
        level = parts[2] if len(parts) > 2 else "fast"
        if agent.repo_index is None:
            return "Repository index: unavailable"
        agent.ensure_repo_index()
        text_out, _ = format_index_verify(agent.repo_index, level=level)
        return text_out
    if action == "tree":
        path = parts[2] if len(parts) > 2 else "."
        depth = 2
        if len(parts) > 3:
            try:
                depth = int(parts[3])
            except ValueError:
                return "usage: /index tree [path] [depth]"
        if agent.repo_index is None:
            return "Repository index: unavailable"
        agent.ensure_repo_index()
        return agent.repo_index.query_tree(path=path, depth=depth)
    return "usage: /index [status|rebuild|verify [fast|full]|tree [path] [depth]]"


def run_index_maintenance(args, workspace):
    exit_code = 0
    ran = False
    index = None
    if getattr(args, "reindex", False):
        index = RepositoryIndex.build(workspace.repo_root)
        print(format_index_status(index, action="rebuilt"))
        ran = True
    if getattr(args, "verify_index", False):
        if index is None:
            index = RepositoryIndex.load(workspace.repo_root)
        if index is None:
            print("Repository index: missing (run --reindex first)", file=sys.stderr)
            return 1, True
        text_out, code = format_index_verify(index, level="fast")
        print(text_out)
        exit_code = max(exit_code, code)
        ran = True
    return exit_code, ran


def build_agent(args):
    """根据 CLI 参数装配出一个可运行的 ForgeCode 实例。

    为什么存在：
    命令行参数只是字符串和开关，runtime 需要的是已经装配好的对象图：
    model client、workspace snapshot、session store、secret 配置等。
    这个函数负责把“启动参数”翻译成“agent 运行现场”。

    输入 / 输出：
    - 输入：`argparse` 解析后的 `args`
    - 输出：一个新的 `ForgeCode`，或一个从旧 session 恢复出来的 `ForgeCode`

    在 agent 链路里的位置：
    它是整个程序启动链路里最靠近 runtime 的装配点。`main()` 先调它，
    得到 agent 后，后面无论是 one-shot 还是 REPL 模式，都会落到 `ask()`。
    """
    # 这里是 CLI 到 runtime 的装配点：
    # 先采集工作区快照和加载项目级环境，再整理 secret 名单、模型后端和 session。
    workspace = WorkspaceContext.build(args.cwd)
    load_project_env(workspace.repo_root)
    configured_secret_names = _configured_secret_names(args)
    store = SessionStore(str(resolve_state_root(workspace.repo_root) / "sessions"))
    model = _build_model_client(args)
    feature_flags = _feature_flags_from_args(args)
    session_id = args.resume
    if session_id == "latest":
        session_id = store.latest()
    if session_id:
        return ForgeCode.from_session(
            model_client=model,
            workspace=workspace,
            session_store=store,
            session_id=session_id,
            approval_policy=args.approval,
            max_steps=args.max_steps,
            max_new_tokens=args.max_new_tokens,
            secret_env_names=configured_secret_names,
            feature_flags=feature_flags,
        )
    return ForgeCode(
        model_client=model,
        workspace=workspace,
        session_store=store,
        approval_policy=args.approval,
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
        secret_env_names=configured_secret_names,
        feature_flags=feature_flags,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Minimal coding agent for DeepSeek, OpenAI-compatible, Anthropic-compatible, or Ollama models.",
    )
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt.")
    parser.add_argument("--cwd", default=".", help="Workspace directory.")
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=None,
        help="Model backend to use. Defaults to FORGE_CODE_PROVIDER (or legacy PICO_PROVIDER) or deepseek.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name override. Defaults to qwen3.5:4b for Ollama, FORGE_CODE_OPENAI_MODEL for openai, FORGE_CODE_ANTHROPIC_MODEL for anthropic, and FORGE_CODE_DEEPSEEK_MODEL for deepseek when set.",
    )
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST, help="Ollama server URL.")
    parser.add_argument("--base-url", default=None, help="Provider API base URL for deepseek, openai, or anthropic.")
    parser.add_argument("--ollama-timeout", type=int, default=300, help="Ollama request timeout in seconds.")
    parser.add_argument("--openai-timeout", type=int, default=300, help="OpenAI-compatible request timeout in seconds.")
    parser.add_argument("--resume", default=None, help="Session id to resume or 'latest'.")
    parser.add_argument("--approval", choices=("ask", "auto", "never"), default="ask", help="Approval policy for risky tools.")
    parser.add_argument(
        "--secret-env-name",
        dest="secret_env_names",
        action="append",
        default=[],
        help="Extra environment variable names to treat as secrets for trace/report redaction.",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="Maximum tool/model iterations per request.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum model output tokens per step.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature sent to Ollama.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling value sent to Ollama.")
    parser.add_argument("--reindex", action="store_true", help="Rebuild the repository index and exit unless a prompt is given.")
    parser.add_argument("--verify-index", action="store_true", help="Verify repository index consistency and exit unless a prompt is given.")
    parser.add_argument("--no-repo-index", action="store_true", help="Disable repository index features for this run.")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    workspace = WorkspaceContext.build(args.cwd)
    load_project_env(workspace.repo_root)
    index_exit, index_ran = run_index_maintenance(args, workspace)
    if index_ran and not args.prompt:
        return index_exit

    agent = build_agent(args)
    if index_ran and agent.repo_index is not None:
        agent.repo_index = RepositoryIndex.load_or_build(agent.root)
        agent.tools = agent._apply_tool_allowlist(agent.build_tools())
        agent._apply_prefix_state(agent.build_prefix())

    model = getattr(agent.model_client, "model", getattr(args, "model", DEFAULT_OLLAMA_MODEL))
    host = getattr(agent.model_client, "host", getattr(agent.model_client, "base_url", getattr(args, "host", DEFAULT_OLLAMA_HOST)))
    print(build_welcome(agent, model=model, host=host))

    if args.prompt:
        # one-shot 模式：只跑一次 ask，不进入 REPL 循环。
        prompt = " ".join(args.prompt).strip()
        if prompt:
            print()
            try:
                print(agent.ask(prompt))
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
        return index_exit

    while True:
        # 交互模式：每次读取一条用户输入，交给同一个 agent，
        # 因此 session history 和 working memory 会跨轮延续。
        try:
            user_input = input("\nforge-code> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            return 0
        if user_input == "/help":
            print(HELP_DETAILS)
            continue
        if user_input == "/memory":
            print(agent.memory_text())
            continue
        if user_input == "/session":
            print(agent.session_path)
            continue
        index_reply = handle_index_repl(agent, user_input)
        if index_reply is not None:
            print(index_reply)
            continue
        if user_input == "/reset":
            agent.reset()
            print("session reset")
            continue

        print()
        try:
            print(agent.ask(user_input))
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
