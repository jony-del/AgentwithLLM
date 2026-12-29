"""Navigation and code-editing tools that round out the Claude-Code-style tool set.

- ``glob``        : fast file-name pattern matching (the name-search complement to
                    ``search_text``'s content search).
- ``multi_edit``  : a sequence of exact-string edits applied to one file atomically.
- ``apply_patch`` : apply a context-anchored unified diff across one or more files.

All are stdlib-only and confined to the workspace via ``WorkspacePathMixin``. They reuse
the shared ``_IGNORED_DIRS`` ignore-list and ``_apply_exact_edit`` helper from
``builtin`` so behaviour stays consistent with ``search_text`` / ``edit_file``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_core.models import ToolRisk, ToolResult
from agent_core.permission_safety import ordinary_read_permission, ordinary_write_permission
from agent_core.permission_types import PermissionContext, PermissionResult
from agent_core.tools.base import (
    ConcurrencySpec,
    ExecutionSafety,
    Tool,
    WorkspacePathMixin,
    read_text_exact,
    write_text_exact,
)
from agent_core.tools.builtin import (
    ExactEditError,
    _apply_exact_edit,
    unified_diff,
)
from agent_core.tools.catalog import builtin_tool
from agent_core.codeintel.snapshots import edit_precondition
from agent_core.unified_diff import PatchError, PatchHunk, PatchOperation, parse_unified_diff

_MAX_GLOB_RESULTS = 200


@builtin_tool
class GlobTool(WorkspacePathMixin, Tool):
    name = "glob"
    description = (
        "Find files by glob pattern (e.g. '**/*.py' or 'src/*.ts'), returning workspace-"
        "relative paths newest-first. Common build/vcs dirs are skipped. Use this to locate "
        "files by name; use search_text to grep their contents."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'."},
            "path": {"type": "string", "description": "Directory to search under; defaults to the workspace root."},
            "max_results": {"type": "integer", "description": "Cap the number of paths returned (default 200)."},
        },
        "required": ["pattern"],
    }
    risk = ToolRisk.READ
    execution_safety = ExecutionSafety.SPECULATIVE_SAFE

    async def check_permissions(
        self, arguments: dict[str, Any], context: PermissionContext
    ) -> PermissionResult:
        return ordinary_read_permission(self.name, arguments, context)

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        return ConcurrencySpec((self.workspace_lock(
            arguments.get("path", "."), "read", subtree=True, requires_success=True, materialize=False
        ),))

    def _invoke(self, arguments: dict[str, object]) -> ToolResult:
        from agent_core.codeintel.legacy import glob
        return glob(self, arguments)


@builtin_tool
class MultiEditTool(WorkspacePathMixin, Tool):
    name = "multi_edit"
    description = (
        "Apply a sequence of precise string replacements to a single workspace file in one "
        "atomic operation. Edits run in order, each seeing the result of the previous; if any "
        "edit fails the file is left untouched. Each edit's `old_string` must be unique unless "
        "`replace_all` is true."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "expected_version": {"type": "object", "description": "Version returned by read_text_file or code_context."},
            "edits": {
                "type": "array",
                "description": "Ordered list of edits to apply.",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                        "replace_all": {"type": "boolean"},
                    },
                    "required": ["old_string", "new_string"],
                },
            },
        },
        "required": ["path", "edits"],
    }
    risk = ToolRisk.WRITE
    accept_edits_safe = True
    execution_safety = ExecutionSafety.TRANSACTIONAL
    transaction_backend = "workspace"

    async def check_permissions(
        self, arguments: dict[str, Any], context: PermissionContext
    ) -> PermissionResult:
        return ordinary_write_permission(self.name, arguments, context)

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        return ConcurrencySpec((self.workspace_lock(arguments["path"], "write"),))

    def _invoke(self, arguments: dict[str, object]) -> ToolResult:
        path = self.resolve_workspace_path(arguments["path"])
        edits = arguments.get("edits")
        if not isinstance(edits, list) or not edits:
            return ToolResult(self.name, "edits must be a non-empty list", ok=False, metadata={"error_type": "BadArgs"})
        if not path.exists():
            return ToolResult(self.name, f"No such file: {path}", ok=False, metadata={"error_type": "NotFound"})

        original = read_text_exact(path)
        edit_precondition(self.workspace, path, arguments.get("expected_version"))
        text = original
        total = 0
        for index, edit in enumerate(edits):
            if not isinstance(edit, dict):
                return ToolResult(self.name, f"edit #{index} is not an object", ok=False, metadata={"error_type": "BadArgs"})
            try:
                text, replaced = _apply_exact_edit(
                    text,
                    str(edit.get("old_string", "")),
                    str(edit.get("new_string", "")),
                    bool(edit.get("replace_all", False)),
                )
            except ExactEditError as exc:
                # Atomic: nothing is written if any edit fails.
                return ToolResult(
                    self.name,
                    f"edit #{index} failed: {exc} (no changes written)",
                    ok=False,
                    metadata={"error_type": exc.error_type, "failed_edit": index, **exc.metadata},
                )
            total += replaced
        write_text_exact(path, text)
        rel = str(arguments.get("path", ""))
        return ToolResult(
            self.name,
            f"Applied {len(edits)} edit(s) ({total} replacement(s)) to {path}",
            metadata={"diff": unified_diff(original, text, rel)},
        )

    def render_args(self, arguments: dict[str, object]) -> str | None:
        edits = arguments.get("edits")
        count = len(edits) if isinstance(edits, list) else 0
        return f"{arguments.get('path', '')}, {count} edits"

    def render_result(self, arguments: dict[str, object], result: ToolResult) -> str | None:
        return result.metadata.get("diff") or None


@builtin_tool
class ApplyPatchTool(WorkspacePathMixin, Tool):
    name = "apply_patch"
    description = (
        "Apply a unified-diff patch across one or more workspace files. Hunks use the declared "
        "position or a unique context match; ambiguous anchors are rejected. "
        "Use '--- /dev/null' as the old path to create a new file. If any hunk's context "
        "can't be located the whole patch is rejected and nothing is written."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "patch": {"type": "string", "description": "The unified diff text."},
            "expected_versions": {"type": "object", "description": "Map of workspace paths to expected file versions."},
        },
        "required": ["patch"],
    }
    risk = ToolRisk.WRITE
    accept_edits_safe = True
    execution_safety = ExecutionSafety.TRANSACTIONAL
    transaction_backend = "workspace"

    async def check_permissions(
        self, arguments: dict[str, Any], context: PermissionContext
    ) -> PermissionResult:
        return ordinary_write_permission(self.name, arguments, context)

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        try:
            patch_set = parse_unified_diff(str(arguments.get("patch", "")))
        except PatchError:
            return ConcurrencySpec((self.workspace_lock(".", "write", subtree=True, materialize=False),))
        locks = tuple(self.workspace_lock(file.target, "write") for file in patch_set.files)
        return ConcurrencySpec(locks)

    def _invoke(self, arguments: dict[str, object]) -> ToolResult:
        patch_text = str(arguments.get("patch", ""))
        try:
            patch_set = parse_unified_diff(patch_text)
        except PatchError as exc:
            return ToolResult(self.name, f"Could not parse patch: {exc}", ok=False, metadata={"error_type": "BadPatch"})

        # Pass 1: compute every new file body before touching disk, so a failure midway
        # leaves the workspace untouched (atomic across files).
        planned: list[tuple[Path, str | None, PatchOperation]] = []
        for patch_file in patch_set.files:
            target = patch_file.target
            path = self.resolve_workspace_path(target)
            versions = arguments.get("expected_versions", {})
            expected = versions.get(target) if isinstance(versions, dict) else None
            edit_precondition(self.workspace, path, expected)
            if patch_file.operation is PatchOperation.CREATE:
                if path.exists():
                    return ToolResult(
                        self.name,
                        f"File already exists: {target}",
                        ok=False,
                        metadata={"error_type": "AlreadyExists"},
                    )
                try:
                    new_text = _apply_hunks("", patch_file.hunks)
                except PatchError as exc:
                    return ToolResult(self.name, str(exc), ok=False, metadata={"error_type": "HunkFailed"})
                planned.append((path, new_text, patch_file.operation))
                continue
            if not path.exists():
                return ToolResult(self.name, f"No such file to patch: {target}", ok=False, metadata={"error_type": "NotFound"})
            original = read_text_exact(path)
            try:
                updated = _apply_hunks(original, patch_file.hunks)
            except PatchError as exc:
                return ToolResult(
                    self.name,
                    f"Hunk did not apply to {target}: {exc} (no changes written)",
                    ok=False,
                    metadata={"error_type": "HunkFailed"},
                )
            if patch_file.operation is PatchOperation.DELETE and updated:
                return ToolResult(
                    self.name,
                    f"Delete patch did not remove all content from {target} (no changes written)",
                    ok=False,
                    metadata={"error_type": "HunkFailed"},
                )
            planned.append(
                (path, None if patch_file.operation is PatchOperation.DELETE else updated, patch_file.operation)
            )

        # Pass 2: write everything.
        for path, planned_text, operation in planned:
            if operation is PatchOperation.DELETE:
                path.unlink()
                continue
            if operation is PatchOperation.CREATE:
                path.parent.mkdir(parents=True, exist_ok=True)
            assert planned_text is not None
            write_text_exact(path, planned_text)
        summary = ", ".join(p.relative_to(self.workspace).as_posix() for p, _, _ in planned)
        return ToolResult(self.name, f"Patched {len(planned)} file(s): {summary}")

    def render_args(self, arguments: dict[str, object]) -> str | None:
        try:
            patch_set = parse_unified_diff(str(arguments.get("patch", "")))
        except PatchError:
            return None
        names = ", ".join(file.target for file in patch_set.files)
        return names or None

    def render_result(self, arguments: dict[str, object], result: ToolResult) -> str | None:
        # The patch argument already *is* a unified diff — show it verbatim.
        return str(arguments.get("patch", "")) or None


# --- unified-diff parsing/application (stdlib only) ------------------------------

# Compatibility shim retained for callers that imported the old private parser;
# all authorization and execution paths above use ``parse_unified_diff``.
def _parse_unified_diff(patch_text: str):
    """Parse into ``[(target_path, hunks, is_new_file), ...]``.

    Each hunk is ``(old_lines, new_lines)``: the context+removed lines to find, and the
    context+added lines to substitute. Line numbers in ``@@`` headers are ignored (we
    anchor on context), which makes the patch resilient to small offset drift.
    """
    patch_set = parse_unified_diff(patch_text)
    return [
        (
            file.target,
            [(list(hunk.old_lines), list(hunk.new_lines)) for hunk in file.hunks],
            file.operation is PatchOperation.CREATE,
        )
        for file in patch_set.files
    ]


def _apply_hunks(original: str, hunks: tuple[PatchHunk, ...]) -> str:
    """Use the declared position or a unique context match; never guess an anchor."""
    file_lines = original.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in original else "\n"
    cursor = 0
    offset = 0
    previous_end = 0
    for hunk in hunks:
        old_block = list(hunk.old_lines)
        base = hunk.old_start - 1 if old_block else hunk.old_start
        if base < previous_end:
            raise PatchError("overlapping or out-of-order hunks")
        expected = base + offset
        contents = [line.rstrip("\r\n") for line in file_lines]
        if not old_block:
            index = expected
            if not cursor <= index <= len(file_lines):
                raise PatchError("insertion position is outside the file")
        elif expected >= cursor and contents[expected:expected + len(old_block)] == old_block:
            index = expected
        else:
            matches = [i for i in range(cursor, len(contents) - len(old_block) + 1)
                       if contents[i:i + len(old_block)] == old_block]
            if len(matches) != 1:
                raise PatchError("context lines not found" if not matches else "ambiguous context; add context or correct the hunk position")
            index = matches[0]
        old_raw = file_lines[index:index + len(old_block)]
        if hunk.old_no_newline and (index + len(old_block) != len(file_lines) or not old_raw or old_raw[-1].endswith(("\n", "\r"))):
            raise PatchError("old newline marker does not match the file")
        replacement: list[str] = []
        for n, line in enumerate(hunk.new_lines):
            source = hunk.new_sources[n] if hunk.new_sources else None
            raw = old_raw[source] if source is not None else line + newline
            if n == len(hunk.new_lines) - 1:
                if hunk.new_no_newline:
                    if index + len(old_block) != len(file_lines):
                        raise PatchError("newline marker is not at end of file")
                    raw = raw.rstrip("\r\n")
                elif not raw.endswith(("\n", "\r")):
                    raw += newline
            replacement.append(raw)
        if replacement and index and not file_lines[index - 1].endswith(("\n", "\r")):
            raise PatchError("cannot insert after an unterminated line; include it in the hunk")
        file_lines[index:index + len(old_block)] = replacement
        cursor = index + len(replacement)
        offset += index - expected + len(replacement) - len(old_block)
        previous_end = base + len(old_block)
    return "".join(file_lines)


def _find_block(haystack: list[str], needle: list[str], start: int) -> int:
    if not needle:
        return -1
    last = len(haystack) - len(needle)
    for i in range(max(start, 0), last + 1):
        if haystack[i:i + len(needle)] == needle:
            return i
    return -1
