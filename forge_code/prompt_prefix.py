import hashlib
import json
import textwrap
from dataclasses import dataclass

from .workspace import now


@dataclass
class PromptPrefix:
    text: str
    hash: str
    workspace_fingerprint: str
    tool_signature: str
    built_at: str


def tool_signature(tools):
    payload = []
    for name in sorted(tools):
        tool = tools[name]
        schema = tool.get("schema")
        if hasattr(schema, "model_json_schema"):
            schema = schema.model_json_schema()
        if tool.get("contract") is not None and not isinstance(schema, dict):
            schema = tool["contract"].json_schema()
        payload.append(
            {
                "name": name,
                "schema": schema,
                "risky": tool["risky"],
                "description": tool["description"],
            }
        )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()


def build_prompt_prefix(workspace, tools, built_at=None, *, native_tools=False, index_overview=""):
    tool_lines = []
    for name, tool in tools.items():
        contract = tool.get("contract")
        if contract is not None:
            fields = contract.prompt_fields()
        else:
            schema = tool.get("schema", {})
            if isinstance(schema, dict) and "properties" in schema:
                fields = ", ".join(
                    f"{key}: {meta.get('type', 'any')}"
                    for key, meta in schema.get("properties", {}).items()
                )
            else:
                fields = ", ".join(f"{key}: {value}" for key, value in dict(schema).items())
        risk = "approval required" if tool["risky"] else "safe"
        tool_lines.append(f"- {name}({fields}) [{risk}] {tool['description']}")
    tool_text = "\n".join(tool_lines)
    if native_tools:
        rules = textwrap.dedent(
            """\
            Rules:
            - Use tools instead of guessing about the workspace.
            - Prefer native function/tool calls when available.
            - Prefer repository index tools for structure, symbols, and dependencies before broad listing.
            - When returning a final answer as text, keep it concise and concrete.
            - Never invent tool results.
            - If the user asks you to create or update a specific file and the path is clear, use write_file or patch_file instead of repeatedly listing files.
            - Before writing tests for existing code, read the implementation first.
            - When writing tests, match the current implementation unless the user explicitly asked you to change the code.
            - New files should be complete and runnable, including obvious imports.
            - Do not repeat the same tool call with the same arguments if it did not help. Choose a different tool or return a final answer.
            - Required tool arguments must not be empty.
            """
        ).strip()
        examples = ""
    else:
        examples = "\n".join(
            [
                '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
                '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
                '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
                '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
                '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
                "<final>Done.</final>",
            ]
        )
        rules = textwrap.dedent(
            """\
            Rules:
            - Use tools instead of guessing about the workspace.
            - Return exactly one <tool>...</tool> or one <final>...</final>.
            - Tool calls must look like:
              <tool>{"name":"tool_name","args":{...}}</tool>
            - For write_file and patch_file with multi-line text, prefer XML style:
              <tool name="write_file" path="file.py"><content>...</content></tool>
            - Final answers must look like:
              <final>your answer</final>
            - Never invent tool results.
            - Keep answers concise and concrete.
            - Prefer repository index tools for structure, symbols, and dependencies before broad listing.
            - If the user asks you to create or update a specific file and the path is clear, use write_file or patch_file instead of repeatedly listing files.
            - Before writing tests for existing code, read the implementation first.
            - When writing tests, match the current implementation unless the user explicitly asked you to change the code.
            - New files should be complete and runnable, including obvious imports.
            - Do not repeat the same tool call with the same arguments if it did not help. Choose a different tool or return a final answer.
            - Required tool arguments must not be empty. Do not call read_file, write_file, patch_file, run_shell, or delegate with args={}.
            """
        ).strip()
    example_block = f"\n\nValid response examples:\n{examples}" if examples else ""
    overview = str(index_overview or "").strip()
    overview_block = f"\n\n{overview}" if overview else ""
    text = textwrap.dedent(
        f"""\
        You are Forge Code, a small local coding agent working inside a local repository.

        {rules}

        Tools:
        {tool_text}{example_block}

        {workspace.text()}{overview_block}
        """
    ).strip()
    signature = tool_signature(tools)
    return PromptPrefix(
        text=text,
        hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        workspace_fingerprint=workspace.fingerprint(),
        tool_signature=signature,
        built_at=built_at or now(),
    )
