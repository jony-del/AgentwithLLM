"""Semantic code retrieval: chunking, drain, query, and graceful degradation."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.embeddings import CodeEmbedder, file_chunks
from agent_core.codeintel.models import SearchRequest
from agent_core.codeintel.service import CodeIntelligenceService

_REAL_MODELS = Path.home() / ".polaris" / "models" / "memory"
requires_models = pytest.mark.skipif(
    not (_REAL_MODELS / "active.json").exists(), reason="memory embedding models not installed"
)


@pytest.fixture
def real_embedder(monkeypatch):
    """Point the backend loader at the real model bundle for this test only."""
    monkeypatch.setenv("POLARIS_MEMORY_MODELS_DIR", str(_REAL_MODELS))
    loaded = CodeEmbedder.load()
    if loaded is None:
        pytest.skip("embedding backend unavailable")
    return loaded


def _write_repo(root: Path) -> None:
    (root / "billing").mkdir(parents=True)
    (root / "billing" / "retry.py").write_text(
        "def retry_payment(order_id, attempts=3):\n"
        "    # Retry a failed charge with exponential backoff and jitter.\n"
        "    for i in range(attempts):\n"
        "        charge(order_id, backoff=2 ** i)\n",
        encoding="utf-8",
    )
    (root / "billing" / "invoice.py").write_text(
        "def render_invoice(customer):\n"
        "    # Format the invoice PDF and email it.\n"
        "    return format_pdf(customer)\n",
        encoding="utf-8",
    )
    (root / "notes.txt").write_text("unrelated prose\n", encoding="utf-8")


def test_file_chunks_symbol_and_file_level() -> None:
    chunks = file_chunks(
        "a/b.py",
        "def alpha():\n    return 1\n\ndef beta():\n    return 2\n",
        [{"name": "alpha", "qualified": "alpha", "kind": "function", "line": 1, "end_line": 2},
         {"name": "beta", "qualified": "beta", "kind": "function", "line": 4, "end_line": 5}],
    )
    assert [c.symbol for c in chunks] == ["alpha", "beta", ""]
    assert chunks[0].text.startswith("a/b.py :: function alpha")
    assert chunks[-1].kind == "file"
    assert all(len(c.text) <= 2200 for c in chunks)


async def test_semantic_disabled_by_default_is_actionable(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root, CodeIntelConfig(watch=False), database=tmp_path / "index" / "code.sqlite3"
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        page = await service.search(SearchRequest("payment retry backoff", kind="semantic"))
        assert not page.hits
        # Actionable either way: models missing, or the index flag is off.
        reasons = " ".join(page.coverage.reasons)
        assert "semantic_unavailable" in reasons or "semantic_index_disabled" in reasons
    finally:
        await service.close()


@requires_models
async def test_semantic_index_recall_with_real_embeddings(tmp_path: Path, real_embedder) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root,
        CodeIntelConfig(watch=False, semantic_index=True),
        database=tmp_path / "index" / "code.sqlite3",
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"] and not status["embeddings_pending"]:
                break
        else:
            raise AssertionError(status)
        assert status["embedded_chunks"] > 0

        page = await service.search(SearchRequest("payment retry backoff logic", kind="semantic"))
        assert page.hits, "expected semantic hits"
        assert page.hits[0].path == "billing/retry.py"
        assert "retry_payment" in page.hits[0].text
        assert all(hit.score is not None for hit in page.hits)
        assert page.hits[0].score >= page.hits[-1].score
        assert page.coverage.complete, page.coverage.reasons

        # Unrelated natural language finds the right file too.
        page2 = await service.search(
            SearchRequest("format and email an invoice to the customer", kind="semantic")
        )
        assert page2.hits and page2.hits[0].path == "billing/invoice.py"
    finally:
        await service.close()


@requires_models
async def test_semantic_index_tracks_edits(tmp_path: Path, real_embedder) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root,
        CodeIntelConfig(watch=False, semantic_index=True),
        database=tmp_path / "index" / "code.sqlite3",
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"] and not status["embeddings_pending"]:
                break
        page = await service.search(SearchRequest("payment retry backoff logic", kind="semantic"))
        assert page.hits and page.hits[0].path == "billing/retry.py"

        # Rewrite the retry module into something unrelated; the semantic index must
        # follow the content (pending -> re-embed -> new answer).
        (root / "billing" / "retry.py").write_text(
            "def garden_water():\n"
            "    # Schedule the sprinklers by sunrise and soil moisture.\n"
            "    return schedule_sprinklers()\n",
            encoding="utf-8",
        )
        from agent_core.codeintel.models import ChangeSet

        await service.publish_changes(ChangeSet("edit1", ("billing/retry.py",)))
        for _ in range(100):
            status = await service.ensure_index()
            if not status["pending"] and not status["embeddings_pending"]:
                break
        page = await service.search(SearchRequest("payment retry backoff logic", kind="semantic"))
        # The stale payment content is gone: any retry.py hit now carries the fresh
        # garden text (vectors re-embedded after the edit), never the old body.
        for hit in page.hits:
            if hit.path == "billing/retry.py":
                assert "retry_payment" not in hit.text
        garden = await service.search(SearchRequest("sprinkler schedule soil moisture", kind="semantic"))
        assert garden.hits and garden.hits[0].path == "billing/retry.py"
    finally:
        await service.close()


async def test_hybrid_rejects_cursor(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root, CodeIntelConfig(watch=False), database=tmp_path / "index" / "code.sqlite3"
    )
    try:
        with pytest.raises(ValueError, match="single fused page"):
            await service.search(SearchRequest("anything", kind="hybrid", cursor="opaque"))
    finally:
        await service.close()


async def test_hybrid_without_models_still_returns_lexical_hits(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root, CodeIntelConfig(watch=False, semantic_index=True),
        database=tmp_path / "index" / "code.sqlite3",
    )
    # Force the embedding backend probe to "absent" without touching global env.
    service._embedder = None
    service._embedder_probed = True
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        page = await service.search(SearchRequest("payment retry backoff", kind="hybrid"))
        # The lexical arm still answers; the semantic arm degrades to a coverage
        # fact instead of failing the fused view.
        assert page.hits and page.hits[0].path == "billing/retry.py"
        assert page.usage["semantic_hits"] == 0
        assert any("semantic_unavailable" in reason for reason in page.coverage.reasons)
        assert any("single-shot RRF" in note for note in page.coverage.unchecked)
    finally:
        await service.close()


@requires_models
async def test_hybrid_fuses_lexical_and_semantic_arms(tmp_path: Path, real_embedder) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    service = CodeIntelligenceService(
        root,
        CodeIntelConfig(watch=False, semantic_index=True),
        database=tmp_path / "index" / "code.sqlite3",
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"] and not status["embeddings_pending"]:
                break
        else:
            raise AssertionError(status)
        page = await service.search(SearchRequest("payment retry backoff logic", kind="hybrid"))
        assert page.hits, "expected fused hits"
        assert page.hits[0].path == "billing/retry.py"
        # Fused RRF score is present, positive, and non-increasing down the page.
        scores = [hit.score for hit in page.hits]
        assert all(score is not None and score > 0 for score in scores)
        assert scores == sorted(scores, reverse=True)
        # Provenance records which arms contributed to each hit.
        assert page.hits[0].precision.startswith("hybrid:")
        assert "bm25" in page.hits[0].precision and "embedding" in page.hits[0].precision
        assert page.usage["lexical_hits"] >= 1 and page.usage["semantic_hits"] >= 1
        assert page.usage["fused_hits"] == len(page.hits)
        # The fused view is single-shot: no cursor for further pages.
        assert page.cursor is None
    finally:
        await service.close()
