"""Relevance ranking for symbol and text search windows."""

from __future__ import annotations

from pathlib import Path

from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.models import SearchRequest
from agent_core.codeintel.ranking import module_of, path_depth, symbol_row_key, penalty_for_test_file
from agent_core.codeintel.service import CodeIntelligenceService


def test_ranking_key_helpers() -> None:
    assert path_depth("a/b/c.py") == 2
    assert module_of("pkg/real.py") == "pkg.real"
    assert penalty_for_test_file("tests/test_foo.py") == 1
    assert penalty_for_test_file("src/foo_test.py") == 1
    assert penalty_for_test_file("src/contest.py") == 0
    best = symbol_row_key(
        "target", name="target", qualified="target", kind="function",
        path="pkg/real.py", line=1, fact=1, refs_module=4, refs_qualified=0, refs_name=3, mtime_ns=1,
    )
    worst = symbol_row_key(
        "target", name="target", qualified="target", kind="variable",
        path="tests/test_a.py", line=1, fact=2, refs_module=0, refs_qualified=0, refs_name=3, mtime_ns=9,
    )
    assert best < worst  # ascending: module-imported, non-test, better kind


async def _built(workspace: Path, database: Path) -> CodeIntelligenceService:
    service = CodeIntelligenceService(
        workspace, CodeIntelConfig(watch=False), database=database
    )
    for _ in range(100):
        status = await service.ensure_index()
        if status["catalog_complete"] and not status["pending"]:
            return service
    raise AssertionError(status)


def _duplicate_repo(root: Path, duplicates: int = 8) -> None:
    """Many identical `target` definitions; one is referenced by qualified name."""
    (root / "pkg").mkdir(parents=True)
    for index in range(duplicates):
        (root / "pkg" / f"copy_{index}.py").write_text(
            "def target():\n    return 1\n", encoding="utf-8"
        )
    (root / "pkg" / "real.py").write_text(
        "def target():\n    return 2\n", encoding="utf-8"
    )
    # A caller that references the qualified form pkg.real.target.
    (root / "pkg" / "user.py").write_text(
        "from pkg.real import target\n\ndef run():\n    return target()\n",
        encoding="utf-8",
    )


async def test_duplicate_symbols_rank_referenced_definition_first(tmp_path: Path) -> None:
    _duplicate_repo(tmp_path / "repo")
    service = await _built(tmp_path / "repo", tmp_path / "index" / "code.sqlite3")
    try:
        page = await service.search(SearchRequest("target", kind="symbol", limit=5))
        assert page.hits, "expected symbol hits"
        # Every hit carries a score, and the best one is the real definition
        # (referenced via its qualified form), not an arbitrary path-ordered copy.
        assert all(hit.score is not None for hit in page.hits)
        # The real definition's module is imported by pkg/user.py, so it ranks
        # above every path-ordered duplicate copy.
        assert page.hits[0].path == "pkg/real.py"
        assert page.hits[0].score >= page.hits[-1].score
    finally:
        await service.close()


async def test_rank_false_restores_path_order(tmp_path: Path) -> None:
    _duplicate_repo(tmp_path / "repo")
    service = await _built(tmp_path / "repo", tmp_path / "index" / "code.sqlite3")
    try:
        page = await service.search(SearchRequest("target", kind="symbol", limit=4, rank=False))
        paths = [hit.path for hit in page.hits]
        assert paths == sorted(paths)
        assert all(hit.score is None for hit in page.hits)
    finally:
        await service.close()


async def test_ranked_pagination_is_complete_and_duplicate_free(tmp_path: Path) -> None:
    _duplicate_repo(tmp_path / "repo", duplicates=8)
    service = await _built(tmp_path / "repo", tmp_path / "index" / "code.sqlite3")
    try:
        seen: list[str] = []
        cursor = None
        for _ in range(10):
            page = await service.search(
                SearchRequest("target", kind="symbol", limit=3, cursor=cursor)
            )
            seen.extend(f"{hit.path}:{hit.start_line}" for hit in page.hits)
            if not page.cursor:
                break
            cursor = page.cursor
        # 8 copies + real definition = 9 symbol hits, paginated 3 per page.
        assert len(seen) == 9
        assert len(set(seen)) == 9, f"duplicated hits across pages: {seen}"
    finally:
        await service.close()


async def test_text_search_ranks_by_relevance_and_scores(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "deep" / "deeper").mkdir(parents=True)
    (root / "deep" / "deeper" / "far.py").write_text(
        "payment_retry_handler = 1\n", encoding="utf-8"
    )
    (root / "top.py").write_text("payment_retry_handler = 2\n", encoding="utf-8")
    service = await _built(root, tmp_path / "index" / "code.sqlite3")
    try:
        page = await service.search(SearchRequest("payment_retry_handler", kind="text", limit=5))
        assert len(page.hits) == 2
        assert all(hit.score is not None for hit in page.hits)
        # Same content, so bm25 ties; the shallower path wins the tiebreak.
        assert page.hits[0].path == "top.py"
    finally:
        await service.close()


async def test_terms_any_matches_individual_words_of_multiword_query(tmp_path: Path) -> None:
    """ANY-term semantics for natural-language queries: exact-phrase matches stay
    the default; terms_any retrieves lines containing any single term."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text(
        "def retry_payment():\n    # exponential backoff after a failure\n    return 1\n",
        encoding="utf-8",
    )
    service = await _built(root, tmp_path / "index" / "code.sqlite3")
    try:
        phrase = await service.search(SearchRequest("retry backoff failure", kind="text"))
        assert not phrase.hits  # the contiguous phrase never appears in code
        any_terms = await service.search(
            SearchRequest("retry backoff failure", kind="text", terms_any=True)
        )
        paths = {(hit.path, hit.start_line) for hit in any_terms.hits}
        # Both lines carry at least one of the terms.
        assert ("a.py", 1) in paths
        assert ("a.py", 2) in paths
        assert all(hit.score is not None for hit in any_terms.hits)  # still bm25-ranked
    finally:
        await service.close()
