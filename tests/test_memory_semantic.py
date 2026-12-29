"""Tests for semantic memory dedup (extraction/dreaming) and recall touch signals."""

from __future__ import annotations

from pathlib import Path

from agent_core.memory.config import MemoryConfig
from agent_core.memory.dreaming import Dreamer
from agent_core.memory.extraction import MemoryExtractor
from agent_core.memory.models import MemoryDocument, MemoryRecord
from agent_core.memory.repository import MemoryRepository
from agent_core.memory.retrieval import RepositoryMemoryRetriever
from agent_core.memory.semantic import SemanticDeduper, has_value_conflict
from agent_core.memory.store import RepositoryMemoryStore
from agent_core.memory.text import tokenize


class MapEmbedding:
    """Explicit text -> vector mapping for precise cosine control in tests."""

    fingerprint = "map-embedding-v1"
    dimension = 2

    def __init__(self, mapping: dict[str, list[float]], default: list[float] | None = None) -> None:
        self.mapping = dict(mapping)
        self.default = default or [0.0, 1.0]

    def embed(self, texts, *, deadline=None):
        del deadline
        return [self.mapping.get(str(text), self.default) for text in texts]


class HashEmbedding:
    """Deterministic fixed-dim encoder for index-driven tests."""

    fingerprint = "hash-embedding-v1"
    dimension = 8

    def embed(self, texts, *, deadline=None):
        del deadline
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in tokenize(str(text)):
                vector[hash(token) % self.dimension] += 1.0
            vectors.append(vector)
        return vectors


class _FakeStore:
    def __init__(self, records: list[MemoryRecord]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        return len(self._records)

    def all(self) -> list[MemoryRecord]:
        return list(self._records)

    async def replace_all(self, records: list[MemoryRecord], *, flush: bool = True) -> None:
        del flush
        self._records = list(records)


PARA_A = "alpha beta gamma delta epsilon zeta"
PARA_B = "alpha beta gamma eta theta iota"
DISTINCT = "kappa lambda mu nu xi omicron"
NONOVERLAP = "sigma tau upsilon phi chi psi"


def _backend() -> MapEmbedding:
    return MapEmbedding(
        {
            PARA_A: [1.0, 0.0],
            PARA_B: [0.999, 0.01],
            DISTINCT: [0.0, 1.0],
            NONOVERLAP: [0.999, 0.01],
        }
    )


def test_semantic_path_catches_what_lexical_misses() -> None:
    # 3/6 shared tokens: below the 0.85 lexical bar, above the 0.5 confirm bar.
    deduper = SemanticDeduper(_backend(), threshold=0.9, confirm=0.5)
    assert deduper.is_duplicate(PARA_A, [PARA_B], lexical_threshold=0.85)
    assert not deduper.is_duplicate(PARA_A, [DISTINCT], lexical_threshold=0.85)


def test_confirm_vetoes_vector_false_positive() -> None:
    # High cosine, but zero lexical overlap -> confirm rejects the pair.
    deduper = SemanticDeduper(_backend(), threshold=0.9, confirm=0.5)
    assert not deduper.is_duplicate(PARA_A, [NONOVERLAP], lexical_threshold=0.85)


def test_semantic_deduper_lexical_fast_path() -> None:
    deduper = SemanticDeduper(_backend(), threshold=0.99, confirm=0.5)
    existing = ["user prefers dark mode in the terminal"]
    assert deduper.is_duplicate(
        "user prefers dark mode in the terminal", existing, lexical_threshold=0.85
    )


def test_value_conflict_blocks_semantic_duplicate() -> None:
    assert has_value_conflict("timeout is 30 seconds", "timeout is 60 seconds")
    assert not has_value_conflict("timeout is 30 seconds", "timeout of 30 seconds")
    near_30 = "the deploy pipeline timeout in production is configured to 30 seconds"
    near_60 = "the deploy pipeline timeout in production is configured to 60 seconds"
    same_60 = "the deploy pipeline timeout in production is configured to 60 seconds exactly"
    backend = MapEmbedding(
        {
            near_30: [1.0, 0.0],
            near_60: [0.999, 0.01],
            same_60: [0.999, 0.02],
        }
    )
    deduper = SemanticDeduper(backend, threshold=0.9, confirm=0.5)
    assert not deduper.is_duplicate(near_30, [near_60], lexical_threshold=0.85)
    assert deduper.is_duplicate(same_60, [near_60], lexical_threshold=0.85)


def test_extractor_semantic_dedup() -> None:
    store = _FakeStore([MemoryRecord(content=PARA_B)])
    extractor = MemoryExtractor(
        None, store, MemoryConfig(), embedding_backend=_backend()  # type: ignore[arg-type]
    )
    assert extractor._is_duplicate(PARA_A)
    assert not extractor._is_duplicate(DISTINCT)


def test_extractor_lexical_fallback_without_backend() -> None:
    store = _FakeStore([MemoryRecord(content="user prefers dark mode in the terminal")])
    extractor = MemoryExtractor(None, store, MemoryConfig())  # type: ignore[arg-type]
    assert extractor._deduper is None
    assert extractor._is_duplicate("user prefers dark mode in the terminal")
    assert not extractor._is_duplicate("deployment uses rolling restarts")


async def test_dreamer_semantic_merge() -> None:
    store = _FakeStore(
        [
            MemoryRecord(content=PARA_A),
            MemoryRecord(content=PARA_B),
            MemoryRecord(content=DISTINCT),
        ]
    )
    dreamer = Dreamer(store, MemoryConfig(), embedding_backend=_backend())
    report = await dreamer.dream(commit=False)
    assert report.merged == 1
    assert len(store) == 3  # dry run: nothing persisted


async def test_dreamer_value_conflict_veto() -> None:
    timeout_30 = "the deploy pipeline timeout in production is configured to 30 seconds"
    timeout_60 = "the deploy pipeline timeout in production is configured to 60 seconds"
    store = _FakeStore(
        [MemoryRecord(content=timeout_30), MemoryRecord(content=timeout_60)]
    )
    backend = MapEmbedding({timeout_30: [1.0, 0.0], timeout_60: [0.999, 0.01]})
    dreamer = Dreamer(store, MemoryConfig(), embedding_backend=backend)
    report = await dreamer.dream(commit=False)
    assert report.merged == 0
    assert any("conflicting values" in detail for detail in report.details)


async def test_dreamer_lexical_merge_without_backend() -> None:
    store = _FakeStore(
        [
            MemoryRecord(content="user prefers dark mode"),
            MemoryRecord(content="user prefers dark mode"),
        ]
    )
    dreamer = Dreamer(store, MemoryConfig())
    report = await dreamer.dream(commit=False)
    assert report.merged == 1


def test_repository_touch_records_access(tmp_path: Path) -> None:
    repository = MemoryRepository(tmp_path / "memory")
    first = repository.write(
        name="Deploy", description="deployment notes", type="project", content="rolling restart"
    )
    second = repository.write(
        name="Billing", description="billing notes", type="project", content="nightly batches"
    )
    touched = repository.touch([first.id, second.id, "missing-id"])
    assert touched == 2
    before = repository.get(first.id)
    assert before is not None
    assert int(before.legacy.get("access_count") or 0) == 1
    assert before.legacy.get("last_accessed_at")
    repository.touch([first.id])
    after = repository.get(first.id)
    assert after is not None
    assert int(after.legacy["access_count"]) == 2
    # Access must not masquerade as a content edit.
    assert after.updated_at == before.updated_at


async def test_retriever_recall_touch_throttled_per_session(tmp_path: Path) -> None:
    repository = MemoryRepository(tmp_path / "memory")
    document = repository.create(
        MemoryDocument(
            id="cat-topic",
            name="Animals",
            description="historical project context",
            type="project",
            content="A cat sleeps on the mat.",
        )
    )
    store = RepositoryMemoryStore(repository)
    retriever = RepositoryMemoryRetriever(
        store,
        repository,
        MemoryConfig(),
        embedding_backend=HashEmbedding(),
        reranker_backend=None,
        index_base=tmp_path / "indexes",
    )
    hits = await retriever.recall("cat", touch=True)
    assert any(hit.id == document.id for hit in hits)
    touched = repository.get(document.id)
    assert touched is not None
    assert int(touched.legacy.get("access_count") or 0) == 1
    # Second recall in the same session: throttled, no extra durable write.
    await retriever.recall("cat", touch=True)
    again = repository.get(document.id)
    assert again is not None
    assert int(again.legacy.get("access_count") or 0) == 1
    # Read-only recall leaves no signal.
    other = repository.create(
        MemoryDocument(
            id="dog-topic",
            name="Animals 2",
            description="historical project context",
            type="project",
            content="A dog guards the yard.",
        )
    )
    await retriever.recall("dog", touch=False)
    untouched = repository.get(other.id)
    assert untouched is not None
    assert int(untouched.legacy.get("access_count") or 0) == 0
