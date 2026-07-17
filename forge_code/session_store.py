import json
from pathlib import Path

from .contracts.runtime import SessionDocument
from .contracts.versions import SESSION_SCHEMA_VERSION


def _dump_document(document):
    payload = document.model_dump()
    payload["history"] = [
        entry.model_dump(exclude_defaults=True)
        for entry in document.history
    ]
    return payload


class SessionStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id):
        return self.root / f"{session_id}.json"

    def save(self, session):
        payload = dict(session)
        payload.setdefault("schema_version", SESSION_SCHEMA_VERSION)
        workspace_root = payload.get("workspace_root", "")
        if workspace_root is not None:
            payload["workspace_root"] = str(workspace_root)
        document = SessionDocument.model_validate(payload)
        path = self.path(document.id)
        path.write_text(json.dumps(_dump_document(document), indent=2), encoding="utf-8")
        session["schema_version"] = SESSION_SCHEMA_VERSION
        return path

    def load(self, session_id):
        raw = json.loads(self.path(session_id).read_text(encoding="utf-8"))
        if raw.get("schema_version") != SESSION_SCHEMA_VERSION:
            raise ValueError(f"unsupported session schema_version: {raw.get('schema_version')}")
        document = SessionDocument.model_validate(raw)
        return _dump_document(document)

    def latest(self):
        files = sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime)
        return files[-1].stem if files else None
