"""Optional semantic code retrieval over the versioned code index.

Chunks (per symbol + one file-level chunk) are embedded with the same
checksummed BGE-M3 ONNX backend the memory subsystem uses, stored as float16
BLOBs in ``code_embeddings``, and queried with an exact numpy scan (cosine) —
the memory ANN path already shows exact scans are the right call well into the
10k-vector range, and code chunks per query scope stay small. Everything here
degrades cleanly: no embedding models installed -> ``CodeEmbedder.load()`` is
None and ``semantic`` queries return an actionable error instead of guessing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_MAX_CHUNK_CHARS = 2000
_FILE_CHUNK_CHARS = 2000


@dataclass(slots=True)
class Chunk:
    path: str
    symbol: str  # "" marks the file-level chunk
    kind: str
    line: int
    end_line: int
    text: str


@dataclass(slots=True)
class SemanticHit:
    path: str
    symbol: str
    kind: str
    line: int
    end_line: int
    score: float
    text: str
    digest: str = ""


class CodeEmbedder:
    """Shared BGE-M3 wrapper (memory model bundle); None when unavailable."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.fingerprint = str(getattr(backend, "fingerprint", "unknown"))
        self.dimension = int(getattr(backend, "dimension", 1024))

    @classmethod
    def load(cls, *, model_threads: int = 4) -> "CodeEmbedder | None":
        try:
            from agent_core.memory.runtime import load_installed_backends

            backend, _reranker = load_installed_backends(model_threads=model_threads)
        except Exception:  # noqa: BLE001 - models absent / runtime unavailable
            return None
        return cls(backend) if backend is not None else None

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.backend.embed(list(texts))
        return [list(map(float, vector)) for vector in vectors]


def file_chunks(path: str, text: str, symbols: list[dict[str, Any]]) -> list[Chunk]:
    """One chunk per symbol (bounded body) plus one file-level chunk."""
    chunks: list[Chunk] = []
    lines = text.splitlines()
    for symbol in symbols[:256]:
        start = max(1, int(symbol["line"]))
        end = min(int(symbol.get("end_line") or start), len(lines))
        body = "\n".join(lines[start - 1 : end])[:_MAX_CHUNK_CHARS]
        header = f"{path} :: {symbol['kind']} {symbol['qualified']}"
        chunks.append(
            Chunk(
                path=path,
                symbol=str(symbol["name"]),
                kind=str(symbol["kind"]),
                line=start,
                end_line=end,
                text=f"{header}\n{body}",
            )
        )
    chunks.append(
        Chunk(
            path=path,
            symbol="",
            kind="file",
            line=1,
            end_line=min(len(lines), 1) or 1,
            text=f"{path}\n{text[:_FILE_CHUNK_CHARS]}",
        )
    )
    return chunks


def _pack(vector: list[float]) -> bytes:
    import numpy as np

    return np.asarray(vector, dtype=np.float16).tobytes()


def _unpack(blob: bytes) -> Any:
    import numpy as np

    return np.frombuffer(blob, dtype=np.float16)


def drain_embeddings(
    store: Any,
    embedder: CodeEmbedder,
    *,
    max_files: int = 128,
    max_mb: int = 256,
    deadline: float | None = None,
) -> dict[str, int]:
    """Embed queued files in bounded batches; returns drain counters.

    Files whose content hash changed since embedding are re-embedded (the pending
    row is only cleared after the vectors match the current file row). Vectors are
    written inside the caller's store batch; a failure leaves the row pending.
    """
    drained = embedded = 0
    deadline = deadline if deadline is not None else time.monotonic() + 30.0
    while time.monotonic() < deadline:
        with store.connect() as db:
            rows = db.execute(
                "SELECT p.path, f.id, f.hash FROM embedding_pending p "
                "JOIN files f ON f.path=p.path ORDER BY p.rowid LIMIT ?",
                (max_files,),
            ).fetchall()
            pending_only = db.execute(
                "SELECT path FROM embedding_pending WHERE path NOT IN (SELECT path FROM files) LIMIT 64"
            ).fetchall()
            for (stale_path,) in pending_only:
                db.execute("DELETE FROM embedding_pending WHERE path=?", (stale_path,))
            if not rows:
                return {"drained": drained, "embedded": embedded}
        for raw, file_id, current_hash in rows:
            if time.monotonic() >= deadline:
                return {"drained": drained, "embedded": embedded}
            try:
                data = (store.root / raw).read_bytes()
            except OSError:
                with store.connect() as db:
                    db.execute("DELETE FROM embedding_pending WHERE path=?", (raw,))
                drained += 1
                continue
            if hashlib.sha256(data).hexdigest() != current_hash:
                # Content moved after the pending row was enqueued; leave it pending.
                continue
            text = data.decode("utf-8", "replace")
            with store.connect() as db:
                symbols = [
                    {"name": name, "qualified": qualified, "kind": kind, "line": line, "end_line": end_line}
                    for name, qualified, kind, line, end_line in db.execute(
                        "SELECT name,qualified,kind,line,end_line FROM symbols WHERE file_id=?",
                        (file_id,),
                    )
                ]
            chunks = file_chunks(raw, text, symbols)
            vectors = embedder.embed([chunk.text for chunk in chunks])
            with store.connect() as db:
                db.execute("DELETE FROM code_embeddings WHERE file_id=?", (file_id,))
                for chunk, vector in zip(chunks, vectors):
                    db.execute(
                        "INSERT OR REPLACE INTO code_embeddings"
                        "(file_id,symbol,kind,line,end_line,vector,dim,fingerprint)"
                        " VALUES(?,?,?,?,?,?,?,?)",
                        (
                            file_id,
                            chunk.symbol,
                            chunk.kind,
                            chunk.line,
                            chunk.end_line,
                            _pack(vector),
                            embedder.dimension,
                            embedder.fingerprint,
                        ),
                    )
                db.execute("DELETE FROM embedding_pending WHERE path=?", (raw,))
            drained += 1
            embedded += len(chunks)
            if _index_bytes(store) > max_mb * 1024 * 1024:
                logger.warning("code embedding index exceeds %d MiB; stopping drain", max_mb)
                return {"drained": drained, "embedded": embedded, "quota": 1}
    return {"drained": drained, "embedded": embedded}


def _index_bytes(store: Any) -> int:
    with store.connect() as db:
        row = db.execute(
            "SELECT COALESCE(SUM(LENGTH(vector)),0) FROM code_embeddings"
        ).fetchone()
    return int(row[0] or 0)


def semantic_search(
    store: Any,
    embedder: CodeEmbedder,
    query: str,
    *,
    limit: int = 20,
    path_prefix: str = ".",
    module: str | None = None,
) -> list[SemanticHit]:
    """Exact cosine scan over stored chunk vectors, best-first."""
    import numpy as np

    query_vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)
    norm = float(np.linalg.norm(query_vector))
    if norm <= 0:
        return []
    query_vector = query_vector / norm

    clauses = ["1=1"]
    args: list[Any] = []
    if path_prefix not in {"", "."}:
        clauses.append("(f.path=? OR f.path LIKE ?)")
        args.extend([path_prefix, path_prefix.rstrip("/") + "/%"])
    if module:
        clauses.append("f.module=?")
        args.append(module)
    hits: list[SemanticHit] = []
    with store.connect() as db:
        rows = db.execute(
            "SELECT f.path, f.hash, e.symbol, e.kind, e.line, e.end_line, e.vector "
            "FROM code_embeddings e JOIN files f ON f.id=e.file_id WHERE " + " AND ".join(clauses),
            args,
        ).fetchall()
        for path, digest, symbol, kind, line, end_line, blob in rows:
            vector = _unpack(blob).astype(np.float32)
            denom = float(np.linalg.norm(vector))
            if denom <= 0:
                continue
            score = float(np.dot(query_vector, vector / denom))
            hits.append(SemanticHit(path, symbol, kind, line, end_line, score, "", digest))
    hits.sort(key=lambda hit: (-hit.score, hit.path, hit.line, hit.symbol))
    return hits[: max(1, limit)]
