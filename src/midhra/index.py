"""Steps 3 and 4a: embed descriptions into Chroma and find similar pairs.

The text stays in the function store; this module keeps only vectors, in a
Chroma collection next to it. Embeddings never go through the LLM API: they
are computed locally with a Hugging Face model through sentence-transformers
(downloaded once from the Hub, then cached), so they cost nothing.

Pick the model with ``MIDHRA_EMBED_MODEL`` (or ``--embed-model``); any
sentence-transformers model on the Hub works. Switching models re-embeds
everything, since vectors from different models cannot be compared.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from midhra.languages import language_group
from midhra.models import FunctionRecord
from midhra.store import FunctionStore

Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]

COLLECTION = "midhra-functions"
_BATCH = 256


DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def embed_model_name(name: str | None = None) -> str:
    return name or os.environ.get("MIDHRA_EMBED_MODEL") or DEFAULT_EMBED_MODEL


def hf_embedder(model_name: str | None = None) -> Embedder:
    """A local Hugging Face embedding model (sentence-transformers), normalized vectors."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embed_model_name(model_name))

    def embed(texts: Sequence[str]) -> list[list[float]]:
        vectors = model.encode(list(texts), normalize_embeddings=True, batch_size=64)
        return [list(map(float, v)) for v in vectors]

    return embed


@dataclass(frozen=True)
class Pair:
    a: FunctionRecord
    b: FunctionRecord
    similarity: float
    """Cosine similarity of the two descriptions; 1.0 for identical bodies."""
    source: str
    """``embedding`` or ``identical-body``."""


def _desc_hash(fn: FunctionRecord) -> str:
    return hashlib.sha256((fn.description or "").encode()).hexdigest()[:16]


class VectorIndex:
    def __init__(
        self,
        path: str | os.PathLike[str],
        embedder: Embedder | None = None,
        *,
        model_name: str | None = None,
    ) -> None:
        """``embedder`` overrides the Hugging Face model (tests pass a fake one);
        ``model_name`` names the vectors' model so a change can be detected."""
        import chromadb

        self.model_name = embed_model_name(model_name) if embedder is None else (
            model_name or "custom"
        )
        self._client = chromadb.PersistentClient(path=str(path))
        col = self._client.get_or_create_collection(
            COLLECTION,
            metadata={"hnsw:space": "cosine", "embed_model": self.model_name},
            embedding_function=None,
        )
        if (col.metadata or {}).get("embed_model") != self.model_name:
            # Vectors from another model are not comparable: start over.
            self._client.delete_collection(COLLECTION)
            col = self._client.create_collection(
                COLLECTION,
                metadata={"hnsw:space": "cosine", "embed_model": self.model_name},
                embedding_function=None,
            )
        self._col = col
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = hf_embedder(self.model_name)
        return self._embedder

    def __len__(self) -> int:
        return self._col.count()

    def sync(self, store: FunctionStore) -> tuple[int, int]:
        """Embed new or changed descriptions; drop vectors of functions that are gone.

        Returns (embedded, removed).
        """
        described = {f.id: f for f in store.find(described=True)}
        existing: dict[str, str] = {}
        got = self._col.get(include=["metadatas"])
        for rid, meta in zip(got["ids"], got["metadatas"] or []):
            existing[rid] = (meta or {}).get("desc_hash", "")

        stale = [rid for rid in existing if rid not in described]
        for i in range(0, len(stale), _BATCH):
            self._col.delete(ids=stale[i : i + _BATCH])

        todo = [f for f in described.values() if existing.get(f.id) != _desc_hash(f)]
        for i in range(0, len(todo), _BATCH):
            batch = todo[i : i + _BATCH]
            vectors = self.embedder([f.description or "" for f in batch])
            self._col.upsert(
                ids=[f.id for f in batch],
                embeddings=[list(v) for v in vectors],
                metadatas=[
                    {
                        "group": language_group(f.language),
                        "language": f.language,
                        "path": f.path,
                        "desc_hash": _desc_hash(f),
                    }
                    for f in batch
                ],
            )
        return len(todo), len(stale)

    def candidate_pairs(
        self,
        store: FunctionStore,
        *,
        threshold: float = 0.85,
        neighbors: int = 5,
        include_judged: bool = False,
    ) -> list[Pair]:
        """Pairs of functions that probably do the same thing, most similar first.

        Combines nearest neighbours by description with functions whose bodies
        are textually identical. Pairs that cannot be merged are left out:
        constructors, a function and one nested inside it, and functions in
        languages that cannot call each other.
        """
        fns = {f.id: f for f in store}
        best: dict[tuple[str, str], Pair] = {}

        def offer(a: FunctionRecord, b: FunctionRecord, sim: float, source: str) -> None:
            if not _mergeable(a, b):
                return
            key = (a.id, b.id) if a.id < b.id else (b.id, a.id)
            if key not in best or best[key].similarity < sim:
                x, y = (a, b) if a.id < b.id else (b, a)
                best[key] = Pair(x, y, round(sim, 4), source)

        for group in store.identical_bodies():
            for i, a in enumerate(group):
                for b in group[i + 1 :]:
                    offer(a, b, 1.0, "identical-body")

        got = self._col.get(include=["embeddings", "metadatas"])
        ids = list(got["ids"])
        embeddings = got["embeddings"]
        metas = got["metadatas"] or [{}] * len(ids)
        by_group: dict[str, list[int]] = {}
        for i, meta in enumerate(metas):
            by_group.setdefault((meta or {}).get("group", ""), []).append(i)

        for group, idxs in by_group.items():
            n = min(neighbors + 1, len(idxs))
            if n < 2:
                continue
            for start in range(0, len(idxs), _BATCH):
                chunk = idxs[start : start + _BATCH]
                res = self._col.query(
                    query_embeddings=[list(embeddings[i]) for i in chunk],
                    n_results=n,
                    where={"group": group},
                    include=["distances"],
                )
                for qi, hit_ids, dists in zip(chunk, res["ids"], res["distances"]):
                    a = fns.get(ids[qi])
                    for hid, dist in zip(hit_ids, dists):
                        b = fns.get(hid)
                        sim = 1.0 - float(dist)
                        if a is None or b is None or a.id == b.id or sim < threshold:
                            continue
                        offer(a, b, sim, "embedding")

        pairs = sorted(best.values(), key=lambda p: (-p.similarity, p.a.id, p.b.id))
        if not include_judged:
            # Accepted-but-not-yet-merged pairs stay (their verdict is reused), and so
            # do unmergeable ones: that check is free and a newer Midhra may allow them.
            pairs = [
                p
                for p in pairs
                if (j := store.judged(p.a, p.b)) is None
                or j["outcome"] in ("proposed", "unmergeable")
            ]
        return pairs


def _mergeable(a: FunctionRecord, b: FunctionRecord) -> bool:
    if language_group(a.language) != language_group(b.language):
        return False
    if "constructor" in (a.kind, b.kind):
        return False
    if a.extra.get("trivial") or b.extra.get("trivial"):
        return False  # stubs, overloads, abstract methods
    if a.path == b.path and (
        a.start_byte <= b.start_byte < a.end_byte or b.start_byte <= a.start_byte < b.end_byte
    ):
        return False  # one contains the other
    return True
