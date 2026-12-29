"""Relevance ranking for code-search candidate windows.

Pure functions, no I/O: the service fetches the same bounded candidate window as
before (deterministic path order), then re-orders it here so the first page of a
duplicate-heavy query surfaces the most useful hits instead of arbitrary ones.
Every key ends in (path, line, fact) so the order is a total, reproducible one —
identical windows always rank identically, which is what offset-based pagination
over the ranked window relies on.
"""

from __future__ import annotations

# Definition kinds ordered by how often they are the intended target of a
# symbol lookup (functions/classes first, constants/variables last).
KIND_WEIGHT = {
    "function": 0,
    "method": 0,
    "class": 0,
    "interface": 0,
    "trait": 0,
    "struct": 0,
    "enum": 1,
    "type": 1,
    "constant": 2,
    "variable": 2,
}

_TEST_MARKERS = (
    "test/",
    "tests/",
    "testing/",
    "spec/",
    "__tests__/",
    "test_",
    "_test.",
    ".test.",
    ".spec.",
    "_spec.",
)


def path_depth(path: str) -> int:
    """Nesting depth; shallower paths are usually the more canonical definition."""
    return path.count("/")


def penalty_for_test_file(path: str) -> int:
    """1 for test/spec files: their duplicate definitions are rarely the target."""
    lowered = "/" + path.lower()
    return int(any(marker in lowered for marker in _TEST_MARKERS))


def module_of(path: str) -> str:
    """Import-style module path for a source file (pkg/real.py -> pkg.real)."""
    stem = path.rsplit(".", 1)[0] if "." in path.rsplit("/", 1)[-1] else path
    return stem.replace("/", ".")


def symbol_row_key(
    query: str,
    *,
    name: str,
    qualified: str,
    kind: str,
    path: str,
    line: int,
    fact: int,
    refs_module: int,
    refs_qualified: int,
    refs_name: int,
    mtime_ns: int,
) -> tuple:
    """Total-order key for one symbol candidate (ascending = best first).

    1. Import edges targeting the file's module are attributable to this exact
       duplicate (the canonical implementation is the one people import).
    2. Test files are penalized. 3. Kind weight. 4. References naming the
       qualified form. 5. References to the bare name (shared across
       duplicates). 6. Deterministic tail for stable paging. With no
       distinguishing signal (degenerate duplicates) this is exactly the
       legacy path order, never worse than unranked.
    """
    del mtime_ns  # weak signal; path order is the stable degenerate fallback
    return (
        -refs_module,
        penalty_for_test_file(path),
        KIND_WEIGHT.get(kind, 3),
        -refs_qualified,
        -refs_name,
        path,
        line,
        fact,
    )


def symbol_score(refs_module: int, refs_qualified: int, refs_name: int) -> float:
    """Opaque higher-is-better score exposed on hits for observability."""
    return float(refs_module * 1000 + refs_qualified * 100 + refs_name)


def text_row_key(*, bm25_rank: float, path: str, line: int, fact: int) -> tuple:
    """Total-order key for one text candidate (ascending = best first).

    FTS5 bm25 (lower = more relevant) dominates; shallow paths break ties.
    """
    return (bm25_rank, path_depth(path), path, line, fact)


def text_score(bm25_rank: float) -> float:
    """Higher-is-better view of the FTS bm25 rank for hit observability."""
    return -float(bm25_rank)
