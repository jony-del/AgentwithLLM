from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Protocol

from agent_core.execution import ExecutionScope, current_execution_scope
from agent_core.memory.config import MemoryConfig
from agent_core.memory.extraction import MEMORY_EXTRACTION_MARKER, parse_memory_items
from agent_core.memory.models import MemoryRecord, DreamReport
from agent_core.memory.security import scan_secrets
from agent_core.memory.semantic import SemanticDeduper, cosine, has_value_conflict
from agent_core.memory.text import lexical_relevance, tokenize
from agent_core.models import Message
from agent_core.providers.base import LLMProvider, ProviderConfig, _supports_scope

_SECONDS_PER_DAY = 86400.0

_INSIGHT_SYSTEM_PROMPT = f"""{MEMORY_EXTRACTION_MARKER}
You are consolidating an agent's long-term memory during an offline "dreaming" pass.
Given a list of existing memories, infer at most two NEW higher-level insights that
generalise or connect them — patterns the individual memories don't state outright.

Respond with ONLY a JSON array (no prose). Each item:
  {{"content": str, "kind": "insight", "importance": 0.0-1.0, "tags": [str]}}
Return [] if no genuinely new insight emerges."""


class DreamStore(Protocol):
    def all(self) -> list[MemoryRecord]: ...
    def __len__(self) -> int: ...
    async def replace_all(self, records: list[MemoryRecord], *, flush: bool = True) -> None: ...


class Dreamer:
    """Offline memory consolidation: decay/forget, merge duplicates, synthesise insight.

    Loosely inspired by how sleep consolidates memory — weak traces fade, similar
    traces fuse, and new abstractions form across them. Pure-stdlib for the first two
    stages; the optional third stage uses the LLM.
    """

    def __init__(
        self,
        store: DreamStore,
        config: MemoryConfig | None = None,
        provider: LLMProvider | None = None,
        provider_config: ProviderConfig | None = None,
        embedding_backend: Any | None = None,
    ) -> None:
        self.store = store
        self.config = config or MemoryConfig()
        self.provider = provider
        self.provider_config = provider_config or ProviderConfig()
        self._deduper = SemanticDeduper.from_config(embedding_backend, self.config)

    async def dream(self, *, commit: bool = True, scope: ExecutionScope | None = None) -> DreamReport:
        """Run the consolidation pass and return a report.

        The decay/merge stages are pure in-memory work; insight synthesis goes through
        the gated ``complete`` so an in-loop caller shares the provider gate, and the commit
        rewrite runs off the loop inside the store. With ``commit=False`` (dry run)
        the report is computed exactly as normal but nothing is persisted — the store
        is left untouched, so callers can preview what dreaming *would* do. ``scope``
        binds the synthesis call to the caller's execution budget (ambient run scope
        when omitted).
        """
        report = DreamReport(scanned=len(self.store))
        survivors = self._consolidate(report)
        insights = await self._synthesize_insights(survivors, report, scope=scope)
        clean = self._quarantine_poisoned([*survivors, *insights], report)
        if commit:
            await self.store.replace_all(clean)
        return report

    def _quarantine_poisoned(
        self, records: list[MemoryRecord], report: DreamReport
    ) -> list[MemoryRecord]:
        """Drop records failing secret scanning so one poisoned entry can no longer
        stall every consolidation pass: excluded records are archived out of the active
        set by the commit (``replace_records``), never re-validated, never re-dreamed.
        Only rule names and the record id are reported, never the content."""
        clean: list[MemoryRecord] = []
        for record in records:
            if scan_secrets("\n".join([record.content, *record.tags])):
                report.quarantined += 1
                report.details.append(
                    f"quarantined [{record.kind}] id={record.id}: secret_detected"
                )
                continue
            clean.append(record)
        return clean

    def _consolidate(self, report: DreamReport) -> list[MemoryRecord]:
        """Run the two pure (no-LLM) stages: forgetting curve, then duplicate merge."""
        now = time.time()
        # Work on copies so the stages' in-place mutation never touches the stored
        # objects until (and unless) we commit — keeping dry runs side-effect-free.
        snapshot = [replace(record, tags=list(record.tags)) for record in self.store.all()]
        survivors = self._decay_and_forget(snapshot, now, report)
        return self._merge_duplicates(survivors, report)

    # --- stage 1: forgetting curve --------------------------------------------

    def _decay_and_forget(self, records: list[MemoryRecord], now: float, report: DreamReport) -> list[MemoryRecord]:
        half_life = max(0.1, self.config.importance_half_life_days)
        survivors: list[MemoryRecord] = []
        for record in records:
            age_days = max(0.0, (now - record.last_accessed_at) / _SECONDS_PER_DAY)
            decay = 0.5 ** (age_days / half_life)
            decayed = record.importance * decay
            # A memory is forgotten only if it has both faded below threshold AND
            # not been recalled enough to prove its worth.
            if decayed < self.config.forget_threshold and record.access_count < self.config.forget_min_access:
                report.forgotten += 1
                report.details.append(f"forgot [{record.kind}] {self._preview(record.content)}")
                continue
            record.importance = round(decayed, 4)
            survivors.append(record)
        return survivors

    # --- stage 2: merge near-duplicates ---------------------------------------

    def _merge_duplicates(self, records: list[MemoryRecord], report: DreamReport) -> list[MemoryRecord]:
        merged: list[MemoryRecord] = []
        consumed: set[str] = set()
        contents = [record.content for record in records]
        vectors = self._deduper.embed_all(contents) if self._deduper is not None else None
        for index, record in enumerate(records):
            if record.id in consumed:
                continue
            cluster = [record]
            tokens = tokenize(record.content)
            record_vector = vectors[index] if vectors is not None else None
            for other_index, other in enumerate(records):
                if other_index <= index or other.id in consumed:
                    continue
                if self._is_merge_veto(record, other, record_vector, vectors, other_index):
                    report.details.append(
                        "merge vetoed (conflicting values): "
                        f"{self._preview(record.content)} <-> {self._preview(other.content)}"
                    )
                    continue
                if self._pair_duplicate(record, other, tokens, record_vector, vectors, other_index):
                    cluster.append(other)
                    consumed.add(other.id)
            if len(cluster) == 1:
                merged.append(record)
                continue
            merged.append(self._fuse(cluster))
            report.merged += len(cluster) - 1
            report.details.append(
                f"merged {len(cluster)} memories -> {self._preview(cluster[0].content)}"
            )
        return merged

    def _pair_duplicate(
        self,
        record: MemoryRecord,
        other: MemoryRecord,
        tokens: set[str],
        record_vector: Any,
        vectors: list[Any] | None,
        other_index: int,
    ) -> bool:
        """Near-duplicate test for one pair: lexical fast path, then semantic two-level."""
        if lexical_relevance(tokens, tokenize(other.content)) >= self.config.merge_threshold:
            return True
        if self._deduper is None or record_vector is None or vectors is None:
            return False
        return self._deduper.is_duplicate(
            record.content,
            [other.content],
            lexical_threshold=self.config.merge_threshold,
            vectors=[vectors[other_index]],
            candidate_vector=record_vector,
        )

    def _is_merge_veto(
        self,
        record: MemoryRecord,
        other: MemoryRecord,
        record_vector: Any,
        vectors: list[Any] | None,
        other_index: int,
    ) -> bool:
        """Veto fusing semantically-near texts that disagree on numeric values."""
        if self._deduper is None or record_vector is None or vectors is None:
            return False
        if not has_value_conflict(record.content, other.content):
            return False
        return cosine(record_vector, vectors[other_index]) >= self._deduper.threshold

    @staticmethod
    def _fuse(cluster: list[MemoryRecord]) -> MemoryRecord:
        # Keep the highest-importance memory as canonical; absorb the rest's
        # salience, tags, and access history so the survivor is strictly stronger.
        canonical = max(cluster, key=lambda record: record.importance)
        tags: list[str] = []
        for record in cluster:
            for tag in record.tags:
                if tag not in tags:
                    tags.append(tag)
        canonical.tags = tags
        canonical.access_count = sum(record.access_count for record in cluster)
        canonical.created_at = min(record.created_at for record in cluster)
        canonical.last_accessed_at = max(record.last_accessed_at for record in cluster)
        # Reinforce: fusing several traces into one makes the survivor more important.
        canonical.importance = min(1.0, canonical.importance + 0.05 * (len(cluster) - 1))
        return canonical

    # --- stage 3: insight synthesis (the "dream") -----------------------------

    async def _synthesize_insights(
        self,
        survivors: list[MemoryRecord],
        report: DreamReport,
        *,
        scope: ExecutionScope | None = None,
    ) -> list[MemoryRecord]:
        request = self._build_insight_request(survivors)
        provider = self.provider
        if request is None or provider is None:
            return []
        try:
            # Legacy providers (without a ``scope`` parameter) take no scope kwarg —
            # the same tolerance the GatedProvider applies.
            scope_kwargs: dict[str, Any] = (
                {"scope": scope or current_execution_scope()} if _supports_scope(provider) else {}
            )
            result = await provider.complete(request, [], self.provider_config, **scope_kwargs)
        except Exception as exc:  # noqa: BLE001 - dreaming is best-effort; never fail the pass
            report.details.append(f"insight synthesis skipped: {type(exc).__name__}")
            return []
        return self._records_from_insight_text(result.content, survivors, report)

    def _build_insight_request(self, survivors: list[MemoryRecord]) -> list[Message] | None:
        if not self.config.synthesize_insights or self.provider is None or len(survivors) < 2:
            return None
        listing = "\n".join(f"- [{record.kind}] {record.content}" for record in survivors)
        return [
            Message("system", _INSIGHT_SYSTEM_PROMPT),
            Message("user", f"Existing memories:\n{listing}"),
        ]

    def _records_from_insight_text(
        self, text: str, survivors: list[MemoryRecord], report: DreamReport
    ) -> list[MemoryRecord]:
        insights: list[MemoryRecord] = []
        existing = survivors
        for item in parse_memory_items(text):
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            tags = [str(tag) for tag in (item.get("tags") or []) if str(tag).strip()]
            if scan_secrets("\n".join([content, *tags])):
                report.quarantined += 1
                report.details.append("insight quarantined: secret_detected")
                continue
            existing_texts = [record.content for record in existing + insights]
            if self._deduper is not None:
                if self._deduper.is_duplicate(
                    content, existing_texts, lexical_threshold=self.config.dedup_threshold
                ):
                    continue
            else:
                tokens = tokenize(content)
                if any(
                    lexical_relevance(tokens, tokenize(text)) >= self.config.dedup_threshold
                    for text in existing_texts
                ):
                    continue
            insights.append(
                MemoryRecord(
                    content=content,
                    kind="insight",
                    importance=self._clamp(item.get("importance"), default=0.6),
                    tags=tags,
                )
            )
        report.insights_added = len(insights)
        for insight in insights:
            report.details.append(f"insight: {self._preview(insight.content)}")
        return insights

    @staticmethod
    def _clamp(value: Any, *, default: float) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _preview(content: str, limit: int = 60) -> str:
        return content if len(content) <= limit else content[:limit] + "…"
