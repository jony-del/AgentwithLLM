"""Optional embedding-backed similarity for memory dedup/merge.

The retrieval stack already ships a checksummed ONNX embedding backend; this module
reuses it for a two-level duplicate judgement (cosine candidate + lexical confirm)
so paraphrased memories collapse instead of coexisting. Every entry point degrades
to the historical lexical-only comparison when no backend is installed, keeping the
pure-stdlib paths (repository, extraction, dreaming) importable and functional.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

from agent_core.memory.text import lexical_relevance, tokenize

# Version/quantity tokens. Two texts that agree on everything except these are
# treated as potentially conflicting facts, never as duplicates.
_VALUE_RE = re.compile(r"(?<![\w])v?\d+(?:\.\d+)*(?:[-+][0-9A-Za-z.-]+)?(?![\w])")


def value_tokens(text: str) -> set[str]:
    """Numeric/version tokens that carry the factual payload of a memory."""
    return {match.group(0) for match in _VALUE_RE.finditer(str(text))}


def has_value_conflict(a: str, b: str) -> bool:
    """Conservative contradiction guard: overlapping texts disagree on values."""
    return bool(value_tokens(a) - value_tokens(b)) or bool(value_tokens(b) - value_tokens(a))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class SemanticDeduper:
    """Two-level duplicate judge: embedding candidate, lexical confirm, value veto.

    A pair counts as duplicate only when the embedding cosine clears ``threshold``
    AND the lexical overlap clears ``confirm`` (guards against vector false-merges)
    AND the texts do not disagree on numeric values (guards against fusing facts
    that differ only in a number, version, or date).
    """

    def __init__(self, backend: Any, *, threshold: float, confirm: float) -> None:
        self.backend = backend
        self.threshold = max(0.0, min(1.0, float(threshold)))
        self.confirm = max(0.0, min(1.0, float(confirm)))

    @classmethod
    def from_config(cls, backend: Any | None, config: Any) -> "SemanticDeduper | None":
        if backend is None or not getattr(config, "semantic_dedup", False):
            return None
        return cls(
            backend,
            threshold=getattr(config, "semantic_dedup_threshold", 0.92),
            confirm=getattr(config, "semantic_dedup_confirm", 0.5),
        )

    def embed_all(self, texts: Sequence[str]) -> list[Sequence[float]] | None:
        """Embed a batch once; ``None`` means the backend failed (caller falls back)."""
        if not texts:
            return []
        try:
            keys = [str(text) for text in texts]
            unique = list(dict.fromkeys(keys))
            vectors = dict(zip(unique, self.backend.embed(unique), strict=True))
        except Exception:  # noqa: BLE001 - dedup must never break extraction/dreaming
            return None
        return [vectors[key] for key in keys]

    def is_duplicate(
        self,
        candidate: str,
        existing: Sequence[str],
        *,
        lexical_threshold: float,
        vectors: list[Sequence[float]] | None = None,
        candidate_vector: Sequence[float] | None = None,
    ) -> bool:
        """True when ``candidate`` duplicates any ``existing`` text.

        The lexical near-identity check (``lexical_threshold``) always applies as an
        independent fast path; the semantic path adds paraphrase recall on top.
        ``vectors``/``candidate_vector`` let batch callers (dreaming) reuse one
        embedding pass instead of re-encoding the corpus per candidate.
        """
        candidate = str(candidate)
        candidate_tokens = tokenize(candidate)
        existing = [str(text) for text in existing]
        # The value-conflict veto covers both paths: texts that differ only in a
        # number/version/date carry new facts (an update), never a duplicate.
        comparable = [text for text in existing if not has_value_conflict(candidate, text)]
        if any(
            lexical_relevance(candidate_tokens, tokenize(text)) >= lexical_threshold
            for text in comparable
        ):
            return True
        if candidate_vector is None or vectors is None:
            embedded = self.embed_all([candidate, *existing])
            if embedded is None:
                return False
            candidate_vector, vectors = embedded[0], embedded[1:]
        for text, vector in zip(existing, vectors):
            if has_value_conflict(candidate, text):
                continue
            if cosine(candidate_vector, vector) < self.threshold:
                continue
            if lexical_relevance(candidate_tokens, tokenize(text)) < self.confirm:
                continue
            return True
        return False
