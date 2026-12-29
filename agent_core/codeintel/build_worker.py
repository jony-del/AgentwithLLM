"""Parse workers for parallel code-index builds.

Import-light by design (no sqlite3, no service): spawned via ProcessPoolExecutor,
so every import here must stay cheap and side-effect free. The worker mirrors the
read/parse half of ``indexer.update_pending`` exactly; the SQLite write half stays
in the parent process (single writer), so parallel and serial builds publish
byte-identical facts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_core.codeintel.backends import manifest_dependencies, structure
from agent_core.codeintel.models import StaleEvidence
from agent_core.codeintel.paths import excluded_path
from agent_core.codeintel.snapshots import contained


@dataclass(slots=True)
class FileFacts:
    """Everything the single-writer parent needs to publish one parsed file."""

    raw: str
    reason: str
    outcome: str  # ready | text_only | deleted | audit_unchanged | stale | skipped
    diagnostic: str = ""
    text: str = ""
    digest: str = ""
    size: int = 0
    mtime_ns: int = 0
    symbols: list[tuple[str, str, str, int, int]] = field(default_factory=list)
    edges: list[tuple[str, str, str, int, str]] = field(default_factory=list)


def _stat_signature(stat: Any) -> tuple[int, int, int]:
    return (stat.st_size, stat.st_mtime_ns, stat.st_ino)


def _read_content(path: Path, max_file_bytes: int, raw: str) -> bytes:
    """Mirror snapshots.read_snapshot's bounds and changed-while-reading check."""
    before = path.stat()
    if before.st_size > max_file_bytes:
        raise ValueError("file_size_limit")
    data = bytearray()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(min(65536, max_file_bytes - len(data) + 1))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > max_file_bytes:
                raise ValueError("file_size_limit")
    after = path.stat()
    if _stat_signature(before) != _stat_signature(after):
        raise StaleEvidence(f"file changed during read: {raw}")
    return bytes(data)


def parse_file(
    root: str,
    raw: str,
    reason: str,
    known_hash: str,
    known_state: str,
    max_file_bytes: int,
    exclude_paths: tuple[str, ...],
) -> FileFacts:
    """Read and structurally parse one workspace file. Pure: no database access.

    Outcomes map one-to-one onto ``update_pending``'s control flow so the parent
    can replay the same publishes: ``deleted`` purges stale entries, ``stale``
    keeps the file queued (content moved mid-parse), ``audit_unchanged`` refreshes
    only stat metadata, ``skipped`` records a diagnostic with no content, and
    ``ready``/``text_only`` carry the full fact payload.
    """
    facts = FileFacts(raw=raw, reason=reason, outcome="ready")
    try:
        if excluded_path(raw, exclude_paths):
            # Same semantics as update_pending's FileNotFoundError branch: purge
            # stale policy entries without ever reading excluded content.
            return FileFacts(raw=raw, reason=reason, outcome="deleted")
        path = contained(Path(root), raw)
        observed = path.stat()
        content = _read_content(path, max_file_bytes, raw)
        facts.digest = hashlib.sha256(content).hexdigest()
        if reason == "audit" and facts.digest == known_hash and known_state in {"ready", "text_only"}:
            stat = path.stat()
            if _stat_signature(observed) != _stat_signature(stat):
                return FileFacts(raw=raw, reason=reason, outcome="stale")
            facts.outcome = "audit_unchanged"
            facts.size = stat.st_size
            facts.mtime_ns = stat.st_mtime_ns
            return facts
        if b"\x00" in content[:8192]:
            facts.outcome = "skipped"
            facts.diagnostic = "binary"
            facts.text = ""
            try:
                stat = contained(Path(root), raw).stat()
                facts.size = stat.st_size
                facts.mtime_ns = stat.st_mtime_ns
            except (OSError, ValueError):
                pass
            return facts
        text = content.decode("utf-8")
        parsed = structure(raw, text)
        if parsed is not None:
            # AST/tree-sitter extraction never executes repository code.
            symbols, edges = parsed
            facts.symbols = [
                (s["name"], s["qualified"], s["kind"], s["line"], s["end_line"]) for s in symbols
            ]
            facts.edges = [
                (e["source"], e["target"], e["kind"], e["line"], e["precision"]) for e in edges
            ]
        else:
            try:
                edges = manifest_dependencies(raw, text)
                facts.edges = [
                    (e["source"], e["target"], e["kind"], e["line"], e["precision"]) for e in edges
                ]
            except (ValueError, TypeError, AttributeError) as exc:
                # A malformed/partially edited manifest remains searchable text.
                facts.outcome = "text_only"
                facts.diagnostic = f"manifest_parse_failed:{type(exc).__name__}"
        stat = path.stat()
        if _stat_signature(observed) != _stat_signature(stat):
            return FileFacts(raw=raw, reason=reason, outcome="stale")
        facts.text = text
        facts.size = stat.st_size
        facts.mtime_ns = stat.st_mtime_ns
        return facts
    except FileNotFoundError:
        return FileFacts(raw=raw, reason=reason, outcome="deleted")
    except StaleEvidence:
        return FileFacts(raw=raw, reason=reason, outcome="stale")
    except (SyntaxError, RecursionError) as exc:
        facts.outcome = "text_only"
        facts.diagnostic = f"parse_failed:{type(exc).__name__}"
        try:
            stat = contained(Path(root), raw).stat()
            if _stat_signature(observed) != _stat_signature(stat):
                return FileFacts(raw=raw, reason=reason, outcome="stale")
            facts.size = stat.st_size
            facts.mtime_ns = stat.st_mtime_ns
        except (OSError, ValueError, UnboundLocalError):
            pass
        return facts
    except (OSError, ValueError, UnicodeError) as exc:
        facts.outcome = "skipped"
        facts.diagnostic = str(exc)[:200]
        facts.text = ""
        try:
            stat = contained(Path(root), raw).stat()
            facts.size = stat.st_size
            facts.mtime_ns = stat.st_mtime_ns
        except (OSError, ValueError):
            pass
        return facts


def parse_batch(job: tuple[str, list[tuple[str, str, str, str]], int, tuple[str, ...]]) -> list[FileFacts]:
    """Pool entry point: parse a chunk of queued items in one worker call.

    Batching amortizes spawn/pickle overhead — one task per chunk instead of one
    task per file. ``job`` is ``(root, [(raw, reason, known_hash, known_state), ...],
    max_file_bytes, exclude_paths)``.
    """
    root, items, max_file_bytes, exclude_paths = job
    return [
        parse_file(root, raw, reason, known_hash, known_state, max_file_bytes, exclude_paths)
        for raw, reason, known_hash, known_state in items
    ]
