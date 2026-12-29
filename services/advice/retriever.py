"""Find passages for a crop disease. Each step can be switched off, so it can be measured."""
import collections
import math
import os
import re
import time

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION = "knowledge"


def load_model(kind, name):
    """Use the local copy when there is one, otherwise download it."""
    from sentence_transformers import CrossEncoder, SentenceTransformer
    cls = {"embedder": SentenceTransformer, "reranker": CrossEncoder}[kind]
    try:
        return cls(name, device="cpu", local_files_only=True)
    except Exception:
        return cls(name, device="cpu")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Standard Okapi BM25 over a small in-memory collection."""

    def __init__(self, texts, k1=1.5, b=0.75):
        docs = [collections.Counter(tokens(t)) for t in texts]
        lengths = [sum(d.values()) for d in docs]
        average = sum(lengths) / max(len(lengths), 1)
        self.postings = collections.defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in doc.items():
                weight = tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
                self.postings[term].append((i, weight))
        self.n = len(docs)

    def scores(self, query):
        out = collections.Counter()
        for term in set(tokens(query)):
            found = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(found) + 0.5) / (len(found) + 0.5))
            for i, weight in found:
                out[i] += idf * weight
        return out


class Retriever:
    def __init__(self, index_dir):
        if not os.path.exists(os.path.join(index_dir, "chroma.sqlite3")):
            raise FileNotFoundError(f"No knowledge index at {index_dir}. Run: python -m scripts.build_index")
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(index_dir, settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_collection(COLLECTION)
        stored = self.collection.get(include=["documents", "metadatas"])
        self.chunks = [{"id": i, "text": t, **m}
                       for i, t, m in zip(stored["ids"], stored["documents"], stored["metadatas"])]
        self.by_id = {c["id"]: c for c in self.chunks}
        self._bm25 = self._embedder = self._reranker = None

    @property
    def embedder(self):
        self._embedder = self._embedder or load_model("embedder", EMBEDDER)
        return self._embedder

    @property
    def reranker(self):
        self._reranker = self._reranker or load_model("reranker", RERANKER)
        return self._reranker

    def vector(self, query, crop, k):
        found = self.collection.query(query_embeddings=self.embedder.encode([query]).tolist(), n_results=k,
                                      where={"crop": crop} if crop else None, include=[])
        return found["ids"][0]

    def bm25(self, query, crop, k):
        self._bm25 = self._bm25 or BM25([c["text"] for c in self.chunks])
        ranked = (self.chunks[i] for i, _ in self._bm25.scores(query).most_common())
        return [c["id"] for c in ranked if not crop or c["crop"] == crop][:k]

    def search(self, query, crop=None, k=5, method="hybrid", rerank=True, pool=20, per_document=2,
               min_score=None, accept=None):
        """Return up to k chunks, best first, each with a score.

        method: vector, bm25, or hybrid (reciprocal rank fusion of both).
        min_score drops weak passages. It only applies to re-ranked scores.
        accept(text) returns False for passages that must not be used.
        """
        if method == "hybrid":
            fused = collections.Counter()
            for ids in (self.vector(query, crop, pool), self.bm25(query, crop, pool)):
                for rank, i in enumerate(ids):
                    fused[i] += 1 / (60 + rank)
            ids = [i for i, _ in fused.most_common(pool)]
        else:
            ids = getattr(self, method)(query, crop, pool)
        chunks = [dict(self.by_id[i], score=None) for i in ids if not accept or accept(self.by_id[i]["text"])]
        if rerank and chunks:
            raw = self.reranker.predict([(query, c["text"]) for c in chunks], activation_fn=_identity())
            for chunk, score in zip(chunks, raw):
                chunk["score"] = 1 / (1 + math.exp(-float(score)))
            chunks.sort(key=lambda c: -c["score"])
            if min_score is not None:
                chunks = [c for c in chunks if c["score"] >= min_score]
        # Prefer variety: passages over the per-document limit only fill places left empty.
        first, rest, seen = [], [], collections.Counter()
        for chunk in chunks:
            seen[chunk["file"]] += 1
            (rest if per_document and seen[chunk["file"]] > per_document else first).append(chunk)
        return (first + rest)[:k]


def _identity():
    import torch
    return torch.nn.Identity()


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    value = function(*args, **kwargs)
    return value, round((time.perf_counter() - start) * 1000)
