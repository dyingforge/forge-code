from __future__ import annotations

import json
import re

from ..contracts.model import FinalAction, RetryAction, ToolCallAction


def parse_model_text(raw: str) -> ToolCallAction | FinalAction | RetryAction:
    text = str(raw)
    if "<tool>" in text and ("<final>" not in text or text.find("<tool>") < text.find("<final>")):
        body = _extract(text, "tool")
        try:
            payload = json.loads(body)
        except Exception:
            return RetryAction(notice=_retry_notice("model returned malformed tool JSON"))
        if not isinstance(payload, dict):
            return RetryAction(notice=_retry_notice("tool payload must be a JSON object"))
        name = str(payload.get("name", "")).strip()
        if not name:
            return RetryAction(notice=_retry_notice("tool payload is missing a tool name"))
        args = payload.get("args", {})
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            return RetryAction(notice=_retry_notice())
        return ToolCallAction(name=name, arguments=args, raw_arguments=json.dumps(args, ensure_ascii=True))
    if "<tool" in text and ("<final>" not in text or text.find("<tool") < text.find("<final>")):
        payload = _parse_xml_tool(text)
        if payload is None:
            return RetryAction(notice=_retry_notice())
        return ToolCallAction(
            name=payload["name"],
            arguments=payload["args"],
            raw_arguments=json.dumps(payload["args"], ensure_ascii=True),
        )
    if "<final>" in text:
        final = _extract(text, "final").strip()
        if final:
            return FinalAction(text=final)
        return RetryAction(notice=_retry_notice("model returned an empty <final> answer"))
    text = text.strip()
    if text:
        return FinalAction(text=text)
    return RetryAction(notice=_retry_notice("model returned an empty response"))


def _retry_notice(problem: str | None = None) -> str:
    prefix = "Runtime notice"
    if problem:
        prefix += f": {problem}"
    else:
        prefix += ": model returned malformed tool output"
    return (
        f"{prefix}. Reply with a valid <tool> call or a non-empty <final> answer. "
        'For multi-line files, prefer <tool name="write_file" path="file.py"><content>...</content></tool>.'
    )


def _parse_xml_tool(raw: str):
    match = re.search(r"<tool(?P<attrs>[^>]*)>(?P<body>.*?)</tool>", raw, re.S)
    if not match:
        return None
    attrs = _parse_attrs(match.group("attrs"))
    name = str(attrs.pop("name", "")).strip()
    if not name:
        return None
    body = match.group("body")
    args = dict(attrs)
    for key in ("content", "old_text", "new_text", "command", "task", "pattern", "path"):
        if f"<{key}>" in body:
            args[key] = _extract_raw(body, key)
    body_text = body.strip("\n")
    if name == "write_file" and "content" not in args and body_text:
        args["content"] = body_text
    if name == "delegate" and "task" not in args and body_text:
        args["task"] = body_text.strip()
    return {"name": name, "args": args}


def _parse_attrs(text: str):
    attrs = {}
    for match in re.finditer(r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text):
        attrs[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
    return attrs


def _extract(text: str, tag: str) -> str:
    start_tag = f"<{tag}>"
    end_tag = f"</{tag}>"
    start = text.find(start_tag)
    if start == -1:
        return text
    start += len(start_tag)
    end = text.find(end_tag, start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


def _extract_raw(text: str, tag: str) -> str:
    start_tag = f"<{tag}>"
    end_tag = f"</{tag}>"
    start = text.find(start_tag)
    if start == -1:
        return text
    start += len(start_tag)
    end = text.find(end_tag, start)
    if end == -1:
        return text[start:]
    return text[start:end]
