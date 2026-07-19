from __future__ import annotations

from pydantic import Field

from .base import StrictModel
from .versions import INDEX_SCHEMA_VERSION


class SymbolRecord(StrictModel):
    name: str
    kind: str
    line: int


class FileRecord(StrictModel):
    path: str
    digest: str
    size: int
    mtime_ns: int
    lang: str
    symbols: list[SymbolRecord] = Field(default_factory=list)
    deps: list[str] = Field(default_factory=list)
    summary: str = ""
    summary_digest: str = ""
    summary_stale: bool = True


class IndexManifest(StrictModel):
    schema_version: str = INDEX_SCHEMA_VERSION
    git_head: str = ""
    root_content_signature: str = ""
    root_stat_signature: str = ""
    file_count: int = 0
    built_at: str = ""
    updated_at: str = ""


class IndexDiff(StrictModel):
    created: list[str] = Field(default_factory=list)
    modified: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.created or self.modified or self.deleted)
