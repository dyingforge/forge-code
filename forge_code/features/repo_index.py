"""仓库级静态索引(Repository Index)。

与 Session Memory 并列的第二层记忆:它保存关于仓库本身的客观结构事实
(目录 Tree、文件 Digest、Symbol Index、Dependency Graph),跨 session 共享,
持久化在 .forge-code/index/ 下。

P1: 静态全量构建、加载、manifest 双签名。
P2: verify_consistency / reconcile 增量对账 + apply_changes 事件驱动更新。
P3: 查询 API、只读工具、prompt Overview。
P4: File Summary 懒生成 + 与 Session Memory 桥接。
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from pydantic import ValidationError

from ..config import resolve_state_root
from ..contracts.index import FileRecord, IndexDiff, IndexManifest, SymbolRecord
from ..contracts.versions import INDEX_SCHEMA_VERSION
from ..workspace import IGNORED_PATH_NAMES, clip, now

SYMBOL_PARSE_MAX_BYTES = 1_000_000
MAX_SYMBOLS_PER_FILE = 1000
BINARY_SNIFF_BYTES = 8192

LANG_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".md": "markdown",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "shell",
}

_GENERIC_SYMBOL_PATTERNS = {
    "javascript": [
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)", "function"),
        (r"^\s*(?:export\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?\(", "function"),
    ],
    "go": [
        (r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)", "function"),
        (r"^\s*type\s+([A-Za-z_]\w*)\s+", "type"),
    ],
    "rust": [
        (r"^\s*(?:pub\s+)?fn\s+([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:pub\s+)?struct\s+([A-Za-z_]\w*)", "struct"),
        (r"^\s*(?:pub\s+)?enum\s+([A-Za-z_]\w*)", "enum"),
        (r"^\s*(?:pub\s+)?trait\s+([A-Za-z_]\w*)", "trait"),
    ],
    "java": [
        (r"^\s*(?:public|private|protected)?\s*(?:static\s+)?class\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:public|private|protected)?\s*interface\s+([A-Za-z_]\w*)", "interface"),
    ],
    "ruby": [
        (r"^\s*def\s+([A-Za-z_]\w*[!?]?)", "function"),
        (r"^\s*class\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*module\s+([A-Za-z_]\w*)", "module"),
    ],
}
_GENERIC_SYMBOL_PATTERNS["typescript"] = _GENERIC_SYMBOL_PATTERNS["javascript"]

_JS_IMPORT_PATTERNS = (
    re.compile(r"""import\s+[^'"]*from\s+['"]([^'"]+)['"]"""),
    re.compile(r"""import\s+['"]([^'"]+)['"]"""),
    re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)"""),
    re.compile(r"""import\(\s*['"]([^'"]+)['"]\s*\)"""),
)
_GO_IMPORT_PATTERN = re.compile(r"""^\s*(?:[A-Za-z_.]\w*\s+)?["`]([^"`]+)["`]""")


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_lang(path):
    return LANG_BY_SUFFIX.get(Path(path).suffix.lower(), "text")


def _is_binary(data):
    return b"\x00" in data[:BINARY_SNIFF_BYTES]


def extract_symbols_python(text):
    symbols = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return symbols
    kinds = {
        ast.FunctionDef: "function",
        ast.AsyncFunctionDef: "function",
        ast.ClassDef: "class",
    }
    for node in ast.walk(tree):
        kind = kinds.get(type(node))
        if kind is None:
            continue
        symbols.append(SymbolRecord(name=node.name, kind=kind, line=node.lineno))
        if len(symbols) >= MAX_SYMBOLS_PER_FILE:
            break
    return symbols


def extract_symbols_generic(text, lang):
    patterns = _GENERIC_SYMBOL_PATTERNS.get(lang)
    if not patterns:
        return []
    compiled = [(re.compile(pattern), kind) for pattern, kind in patterns]
    symbols = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for regex, kind in compiled:
            match = regex.match(line)
            if match:
                symbols.append(SymbolRecord(name=match.group(1), kind=kind, line=line_number))
                break
        if len(symbols) >= MAX_SYMBOLS_PER_FILE:
            break
    return symbols


def extract_symbols(text, lang):
    if lang == "python":
        return extract_symbols_python(text)
    return extract_symbols_generic(text, lang)


def extract_deps_python(text):
    deps = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return deps
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            deps.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            deps.append("." * (node.level or 0) + module)
    return deps


def extract_deps_generic(text, lang):
    if lang in {"javascript", "typescript"}:
        deps = []
        for pattern in _JS_IMPORT_PATTERNS:
            deps.extend(pattern.findall(text))
        return deps
    if lang == "go":
        return [match for line in text.splitlines() if (match := _extract_go_import(line))]
    return []


def _extract_go_import(line):
    stripped = line.strip()
    if not (stripped.startswith('"') or stripped.startswith("`") or stripped.startswith("import")):
        return None
    match = _GO_IMPORT_PATTERN.match(stripped.replace("import", "", 1) if stripped.startswith("import") else stripped)
    return match.group(1) if match else None


def extract_deps(text, lang):
    if lang == "python":
        return extract_deps_python(text)
    return extract_deps_generic(text, lang)


def _dedupe(items):
    seen = set()
    result = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


class IndexStore:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.entries_path = self.root / "entries.json"
        self.tree_path = self.root / "tree.json"
        self.symbols_path = self.root / "symbols.json"
        self.deps_path = self.root / "deps.json"

    def _write(self, path, payload):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _read(path):
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def write_all(self, manifest, entries, tree, symbols, deps):
        self._write(self.manifest_path, manifest)
        self._write(self.entries_path, entries)
        self._write(self.tree_path, tree)
        self._write(self.symbols_path, symbols)
        self._write(self.deps_path, deps)

    def read_manifest(self):
        return self._read(self.manifest_path)

    def read_entries(self):
        return self._read(self.entries_path)


class RepositoryIndex:
    def __init__(self, root, store, manifest, entries):
        self.root = Path(root)
        self.store = store
        self.manifest = manifest
        self.entries = entries

    @classmethod
    def _default_store(cls, root):
        return IndexStore(resolve_state_root(root) / "index")

    @classmethod
    def load_or_build(cls, root, store=None):
        store = store or cls._default_store(root)
        index = cls.load(root, store)
        if index is not None:
            return index
        return cls.build(root, store)

    @classmethod
    def load(cls, root, store=None):
        store = store or cls._default_store(root)
        raw_manifest = store.read_manifest()
        if not isinstance(raw_manifest, dict):
            return None
        if raw_manifest.get("schema_version") != INDEX_SCHEMA_VERSION:
            return None
        raw_entries = store.read_entries()
        if not isinstance(raw_entries, dict) or "entries" not in raw_entries:
            return None
        try:
            manifest = IndexManifest.model_validate(raw_manifest)
            entries = {
                str(path): FileRecord.model_validate(record)
                for path, record in raw_entries["entries"].items()
            }
        except ValidationError:
            return None
        return cls(root, store, manifest, entries)

    @classmethod
    def build(cls, root, store=None):
        root = Path(root).resolve()
        store = store or cls._default_store(root)
        entries = {}
        for rel_path, abs_path in _iter_repo_files(root):
            record = _build_file_record(rel_path, abs_path)
            if record is not None:
                entries[rel_path] = record
        timestamp = now()
        manifest = IndexManifest(
            schema_version=INDEX_SCHEMA_VERSION,
            git_head=_git_head(root),
            root_content_signature=_content_signature(entries),
            root_stat_signature=_stat_signature_from_entries(entries),
            file_count=len(entries),
            built_at=timestamp,
            updated_at=timestamp,
        )
        index = cls(root, store, manifest, entries)
        index.save()
        return index

    def save(self):
        self.store.write_all(
            manifest=self.manifest.model_dump(),
            entries={"entries": {path: record.model_dump() for path, record in self.entries.items()}},
            tree=self._build_tree(),
            symbols=self._build_symbol_projection(),
            deps=self._build_dep_projection(),
        )

    def current_stat_signature(self):
        parts = []
        for rel_path, abs_path in _iter_repo_files(self.root):
            try:
                stat = abs_path.stat()
            except OSError:
                continue
            parts.append(f"{rel_path}:{stat.st_size}:{stat.st_mtime_ns}")
        return _sha256_text("\n".join(sorted(parts)))

    def current_content_signature(self):
        parts = []
        for rel_path, abs_path in _iter_repo_files(self.root):
            try:
                digest = _sha256_bytes(abs_path.read_bytes())
            except OSError:
                continue
            parts.append(f"{rel_path}:{digest}")
        return _sha256_text("\n".join(sorted(parts)))

    def is_consistent(self, level="fast"):
        if level == "full":
            return self.current_content_signature() == self.manifest.root_content_signature
        current_head = _git_head(self.root)
        if self.manifest.git_head and current_head and self.manifest.git_head != current_head:
            return False
        return self.current_stat_signature() == self.manifest.root_stat_signature

    def verify_consistency(self, level="fast"):
        fs_stats = _scan_fs_stats(self.root)
        indexed = set(self.entries)
        present = set(fs_stats)
        created = sorted(present - indexed)
        deleted = sorted(indexed - present)
        common = present & indexed
        if level == "full":
            modified = sorted(
                path
                for path in common
                if _file_digest(self.root / path) != self.entries[path].digest
            )
            return IndexDiff(created=created, modified=modified, deleted=deleted)

        suspect = {
            path
            for path in common
            if (fs_stats[path][0], fs_stats[path][1])
            != (self.entries[path].size, self.entries[path].mtime_ns)
        }
        current_head = _git_head(self.root)
        previous_head = self.manifest.git_head
        if previous_head and current_head and previous_head != current_head:
            suspect |= set(_git_diff_names(self.root, previous_head, current_head)) & common
        modified = sorted(
            path
            for path in suspect
            if path in self.entries and _file_digest(self.root / path) != self.entries[path].digest
        )
        return IndexDiff(created=created, modified=modified, deleted=deleted)

    def reconcile(self, level="fast"):
        if level == "fast" and self.current_stat_signature() == self.manifest.root_stat_signature:
            current_head = _git_head(self.root)
            if current_head == self.manifest.git_head:
                return IndexDiff()
        diff = self.verify_consistency(level=level)
        self._sync_touched_stats(diff)
        if diff.is_empty():
            current_head = _git_head(self.root)
            if self.manifest.git_head != current_head:
                self.manifest.git_head = current_head
                self.manifest.updated_at = now()
                self.save()
            return diff
        self._apply_diff(diff)
        return diff

    def apply_changes(self, created=(), modified=(), deleted=()):
        created_paths = [path for path in (self._canonical_path(item) for item in created) if path]
        modified_paths = [path for path in (self._canonical_path(item) for item in modified) if path]
        deleted_paths = [path for path in (self._canonical_path(item) for item in deleted) if path]
        present = {path for path, _ in _iter_repo_files(self.root)}
        normalized_created = []
        normalized_modified = []
        for path in _dedupe([*created_paths, *modified_paths]):
            if path not in present:
                if path in self.entries:
                    deleted_paths.append(path)
                continue
            if path in self.entries:
                normalized_modified.append(path)
            else:
                normalized_created.append(path)
        normalized_deleted = [
            path for path in _dedupe(deleted_paths)
            if path in self.entries and path not in present
        ]
        diff = IndexDiff(
            created=sorted(normalized_created),
            modified=sorted(normalized_modified),
            deleted=sorted(normalized_deleted),
        )
        if diff.is_empty():
            return diff
        self._apply_diff(diff)
        return diff

    def reindex_file(self, path):
        path = self._canonical_path(path)
        if not path:
            return False
        abs_path = self.root / path
        if not abs_path.is_file():
            if path in self.entries:
                self.apply_changes(deleted=[path])
                return True
            return False
        if path in self.entries:
            self.apply_changes(modified=[path])
        else:
            self.apply_changes(created=[path])
        return True

    def overview_text(self, max_dirs=12):
        top_counts = {}
        for path in self.entries:
            top = path.split("/", 1)[0]
            top_counts[top] = top_counts.get(top, 0) + 1
        ranked = sorted(top_counts.items(), key=lambda item: (-item[1], item[0]))[:max_dirs]
        top_line = ", ".join(f"{name}({count})" for name, count in ranked) or "-"
        status = "consistent" if self.is_consistent(level="fast") else "stale"
        head = self.manifest.git_head[:12] if self.manifest.git_head else "-"
        return "\n".join(
            [
                "Repository index:",
                f"- status: {status}",
                f"- files: {self.manifest.file_count}",
                f"- git_head: {head}",
                f"- top_dirs: {top_line}",
                "- query with index_tree / index_symbol / index_deps / file_summary",
            ]
        )

    def query_tree(self, path=".", depth=2, limit=200):
        root_path = str(path or ".").strip() or "."
        if root_path in {".", ""}:
            prefix = ""
            display_root = "."
        else:
            prefix = self._canonical_path(root_path)
            if not prefix:
                return f"error: path escapes workspace: {path}"
            display_root = prefix
            if prefix in self.entries:
                return f"[F] {prefix}"
            if not any(item.startswith(prefix + "/") for item in self.entries):
                return f"(missing) {prefix}"

        max_depth = max(1, int(depth))
        nodes = {}
        for rel_path in self.entries:
            if prefix:
                if not rel_path.startswith(prefix + "/"):
                    continue
                relative = rel_path[len(prefix) + 1 :]
            else:
                relative = rel_path
            parts = relative.split("/")
            if len(parts) > max_depth:
                key = tuple(parts[:max_depth])
                nodes[key] = "dir_truncated"
                for index in range(max_depth - 1):
                    nodes.setdefault(tuple(parts[: index + 1]), "dir")
                continue
            for index in range(len(parts) - 1):
                nodes.setdefault(tuple(parts[: index + 1]), "dir")
            nodes[tuple(parts)] = "file"

        lines = []
        for key in sorted(nodes, key=lambda item: (item, nodes[item])):
            indent = "  " * (len(key) - 1)
            name = key[-1]
            kind = nodes[key]
            if kind == "file":
                lines.append(f"{indent}[F] {name}")
            elif kind == "dir_truncated":
                lines.append(f"{indent}[D] {name}/...")
            else:
                lines.append(f"{indent}[D] {name}/")
            if len(lines) >= limit:
                lines.append(f"...[truncated at {limit} entries]")
                break
        header = f"Tree: {display_root} (depth={max_depth})"
        body = "\n".join(lines) if lines else "(empty)"
        return f"{header}\n{body}"

    def query_symbol(self, name, limit=50):
        needle = str(name or "").strip()
        if not needle:
            return "error: name must not be empty"
        matches = []
        lowered = needle.lower()
        for rel_path, record in sorted(self.entries.items()):
            for symbol in record.symbols:
                if symbol.name.lower() != lowered and lowered not in symbol.name.lower():
                    continue
                matches.append(f"{rel_path}:{symbol.line} {symbol.kind} {symbol.name}")
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break
        if not matches:
            return f"(no symbols matching {needle})"
        return "\n".join([f"Symbols: {needle}", *matches])

    def query_deps(self, path):
        rel = self._canonical_path(path)
        if not rel:
            return f"error: path escapes workspace: {path}"
        record = self.entries.get(rel)
        if record is None:
            return f"(not indexed) {rel}"
        projection = self._build_dep_projection().get(rel, {"internal": [], "external": []})
        lines = [
            f"Deps: {rel}",
            f"- lang: {record.lang}",
            f"- internal: {', '.join(projection['internal']) or '-'}",
            f"- external: {', '.join(projection['external']) or '-'}",
            f"- raw: {', '.join(record.deps) or '-'}",
        ]
        return "\n".join(lines)

    def get_file_summary(self, path):
        rel = self._canonical_path(path)
        if not rel:
            return None
        record = self.entries.get(rel)
        if record is None:
            return None
        if not record.summary or record.summary_stale or record.summary_digest != record.digest:
            return None
        return {
            "path": rel,
            "summary": record.summary,
            "digest": record.digest,
            "summary_digest": record.summary_digest,
            "summary_stale": False,
            "lang": record.lang,
        }

    def set_file_summary(self, path, summary, *, persist=True):
        rel = self._canonical_path(path)
        if not rel or rel not in self.entries:
            return False
        text = clip(str(summary).strip(), 500)
        if not text:
            return False
        record = self.entries[rel]
        self.entries[rel] = record.model_copy(
            update={
                "summary": text,
                "summary_digest": record.digest,
                "summary_stale": False,
            }
        )
        if persist:
            self.save()
        return True

    def mark_summary_stale(self, path, *, persist=True):
        rel = self._canonical_path(path)
        if not rel or rel not in self.entries:
            return False
        record = self.entries[rel]
        if record.summary_stale and not record.summary:
            return False
        self.entries[rel] = record.model_copy(update={"summary_stale": True})
        if persist:
            self.save()
        return True

    def ensure_file_summary(self, path, *, persist=True):
        existing = self.get_file_summary(path)
        if existing is not None:
            return existing
        rel = self._canonical_path(path)
        if not rel or rel not in self.entries:
            return None
        record = self.entries[rel]
        text = ""
        if record.lang != "binary":
            try:
                text = (self.root / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
        summary = build_static_summary(record, text)
        if not self.set_file_summary(rel, summary, persist=persist):
            return None
        return self.get_file_summary(rel)

    def query_file_summary(self, path):
        rel = self._canonical_path(path)
        if not rel:
            return f"error: path escapes workspace: {path}"
        if rel not in self.entries:
            return f"(not indexed) {rel}"
        payload = self.ensure_file_summary(rel)
        record = self.entries[rel]
        symbol_names = ", ".join(symbol.name for symbol in record.symbols[:20]) or "-"
        summary = payload["summary"] if payload else (record.summary.strip() or "(none)")
        stale = "no" if payload else ("yes" if record.summary_stale else "no")
        return "\n".join(
            [
                f"File: {rel}",
                f"- lang: {record.lang}",
                f"- digest: {record.digest[:16]}",
                f"- symbols: {symbol_names}",
                f"- summary_stale: {stale}",
                f"- summary: {summary}",
            ]
        )

    def _canonical_path(self, raw_path):
        text = str(raw_path).strip()
        if not text:
            return ""
        path = Path(text)
        candidate = path if path.is_absolute() else self.root / path
        try:
            resolved = candidate.resolve()
            return resolved.relative_to(self.root.resolve()).as_posix()
        except (ValueError, OSError):
            return ""

    def _sync_touched_stats(self, diff):
        skip = set(diff.created) | set(diff.modified) | set(diff.deleted)
        changed = False
        for rel_path, abs_path in _iter_repo_files(self.root):
            if rel_path in skip or rel_path not in self.entries:
                continue
            try:
                stat = abs_path.stat()
            except OSError:
                continue
            record = self.entries[rel_path]
            if record.size == stat.st_size and record.mtime_ns == stat.st_mtime_ns:
                continue
            digest = _file_digest(abs_path)
            if digest != record.digest:
                continue
            self.entries[rel_path] = record.model_copy(
                update={"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            )
            changed = True
        if changed:
            self._refresh_manifest(persist=True)
        return changed

    def _apply_diff(self, diff):
        deleted_summaries = {}
        for path in diff.deleted:
            previous = self.entries.pop(path, None)
            if previous is not None and previous.summary:
                deleted_summaries.setdefault(previous.digest, {
                    "summary": previous.summary,
                    "summary_digest": previous.summary_digest,
                    "summary_stale": previous.summary_stale,
                })
        for path in [*diff.created, *diff.modified]:
            previous = self.entries.get(path)
            record = _build_file_record(path, self.root / path)
            if record is None:
                self.entries.pop(path, None)
                continue
            if previous is not None and previous.digest == record.digest:
                record = previous.model_copy(
                    update={"size": record.size, "mtime_ns": record.mtime_ns}
                )
            elif previous is not None and previous.summary:
                record = record.model_copy(
                    update={
                        "summary": previous.summary,
                        "summary_digest": previous.summary_digest,
                        "summary_stale": True,
                    }
                )
            elif path in diff.created and record.digest in deleted_summaries and not record.summary:
                payload = deleted_summaries.pop(record.digest)
                record = record.model_copy(update=payload)
            self.entries[path] = record
        self._refresh_manifest(persist=True)

    def _refresh_manifest(self, persist=True):
        self.manifest = IndexManifest(
            schema_version=INDEX_SCHEMA_VERSION,
            git_head=_git_head(self.root),
            root_content_signature=_content_signature(self.entries),
            root_stat_signature=_stat_signature_from_entries(self.entries),
            file_count=len(self.entries),
            built_at=self.manifest.built_at or now(),
            updated_at=now(),
        )
        if persist:
            self.save()

    def _build_tree(self):
        tree = {}
        for rel_path in sorted(self.entries):
            parts = rel_path.split("/")
            node = tree
            for part in parts[:-1]:
                child = node.get(part)
                if not isinstance(child, dict):
                    child = {}
                    node[part] = child
                node = child
            node[parts[-1]] = None
        return tree

    def _build_symbol_projection(self):
        projection = {}
        for rel_path, record in self.entries.items():
            for symbol in record.symbols:
                projection.setdefault(symbol.name, []).append(f"{rel_path}:{symbol.line}")
        return {name: sorted(locations) for name, locations in projection.items()}

    def _build_dep_projection(self):
        module_index = _module_index(self.entries)
        projection = {}
        for rel_path, record in self.entries.items():
            internal = []
            external = []
            for dep in _dedupe(record.deps):
                if _resolve_internal_dep(dep, rel_path, module_index):
                    internal.append(dep)
                else:
                    external.append(dep)
            projection[rel_path] = {"internal": sorted(internal), "external": sorted(external)}
        return projection


def build_static_summary(record, text="", limit=180):
    parts = []
    lang = str(getattr(record, "lang", "") or "").strip()
    if lang and lang != "binary":
        parts.append(lang)
    symbols = list(getattr(record, "symbols", []) or [])
    if symbols:
        parts.append(", ".join(symbol.name for symbol in symbols[:8]))
    deps = list(getattr(record, "deps", []) or [])
    if deps:
        parts.append("deps: " + ", ".join(deps[:6]))
    if text and lang != "binary":
        lines = []
        for raw in str(text).splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            lines.append(line)
            if len(lines) >= 2:
                break
        if lines:
            parts.append(" | ".join(lines))
    if not parts:
        return "(empty)"
    return clip(" · ".join(parts), limit)


def _build_file_record(rel_path, abs_path):
    try:
        data = abs_path.read_bytes()
        stat = abs_path.stat()
    except OSError:
        return None
    digest = _sha256_bytes(data)
    lang = detect_lang(rel_path)
    if _is_binary(data):
        return FileRecord(path=rel_path, digest=digest, size=stat.st_size, mtime_ns=stat.st_mtime_ns, lang="binary")
    symbols = []
    deps = []
    if len(data) <= SYMBOL_PARSE_MAX_BYTES:
        text = data.decode("utf-8", errors="replace")
        symbols = extract_symbols(text, lang)
        deps = _dedupe(extract_deps(text, lang))
    return FileRecord(
        path=rel_path,
        digest=digest,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        lang=lang,
        symbols=symbols,
        deps=deps,
    )


def _file_digest(abs_path):
    try:
        return _sha256_bytes(Path(abs_path).read_bytes())
    except OSError:
        return ""


def _scan_fs_stats(root):
    stats = {}
    for rel_path, abs_path in _iter_repo_files(root):
        try:
            stat = abs_path.stat()
        except OSError:
            continue
        stats[rel_path] = (stat.st_size, stat.st_mtime_ns)
    return stats


def _git_diff_names(root, old_head, new_head):
    if not old_head or not new_head or old_head == new_head:
        return []
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{old_head}..{new_head}"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except Exception:
        return []
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def _content_signature(entries):
    parts = [f"{path}:{record.digest}" for path, record in entries.items()]
    return _sha256_text("\n".join(sorted(parts)))


def _stat_signature_from_entries(entries):
    parts = [f"{path}:{record.size}:{record.mtime_ns}" for path, record in entries.items()]
    return _sha256_text("\n".join(sorted(parts)))


def _module_index(entries):
    modules = set()
    top_dirs = set()
    for rel_path in entries:
        parts = rel_path.split("/")
        top_dirs.add(parts[0])
        if rel_path.endswith(".py"):
            module = rel_path[:-3].replace("/", ".")
            modules.add(module)
            if module.endswith(".__init__"):
                modules.add(module[: -len(".__init__")])
    return {"modules": modules, "top_dirs": top_dirs}


def _resolve_internal_dep(dep, rel_path, module_index):
    if dep.startswith("."):
        return True
    root_token = dep.split(".")[0].split("/")[0]
    if root_token in module_index["top_dirs"]:
        return True
    return dep in module_index["modules"]


def _git_head(root):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def _git_tracked_files(root):
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except Exception:
        return None
    return [entry for entry in result.stdout.split("\0") if entry]


def _iter_repo_files(root):
    root = Path(root).resolve()
    tracked = _git_tracked_files(root)
    if tracked is not None:
        candidates = (root / rel for rel in tracked)
    else:
        candidates = root.rglob("*")
    seen = set()
    for abs_path in candidates:
        try:
            rel = abs_path.resolve().relative_to(root)
        except (ValueError, OSError):
            continue
        rel_parts = rel.parts
        if not rel_parts or any(part in IGNORED_PATH_NAMES for part in rel_parts):
            continue
        if abs_path.is_symlink() or not abs_path.is_file():
            continue
        rel_posix = rel.as_posix()
        if rel_posix in seen:
            continue
        seen.add(rel_posix)
        yield rel_posix, abs_path
