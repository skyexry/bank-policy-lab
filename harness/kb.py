"""Read-only search and product navigation over banking documents.

Rank documents by title and body using BM25Plus and dense embeddings, then combine
the two rankings by weighted reciprocal rank fusion. The product directory groups
document IDs by family after removing the trailing three-digit sequence number.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re

import numpy as np
from rank_bm25 import BM25Plus

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
APOS = str.maketrans({"‘": "'", "’": "'"})
DOC_ID = re.compile(r"^doc_(?P<family>.+)_(?P<seq>[0-9]{3})$")
RRF_K = 60
WEIGHTS = {"bm25": 1.0, "semantic": 2.0}
CANDIDATES = 16  # Maximum candidates per ranker before fusion.
MAX_RECORD_CHARS = 8000  # Default character limit on an individual search result.
EMBED_MODEL = "text-embedding-3-large"


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.translate(APOS).casefold())


def embed_text(doc: dict) -> str:
    return f"{doc['title']}\n\n{doc['content']}"


def embed(texts: list[str]) -> np.ndarray:
    """OpenAI embeddings through litellm (the session proxy supplies the credential)."""
    import litellm
    out = []
    for i in range(0, len(texts), 64):
        r = litellm.embedding(model=EMBED_MODEL, input=texts[i:i + 64])
        out.extend(d["embedding"] for d in r.data)
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class KB:
    def __init__(self, documents_dir: str, vectors_path: str | None):
        docs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(documents_dir, "*.json")))]
        self.docs = {d["id"]: d for d in docs}
        self.ids = [d["id"] for d in docs]
        self.corpus_sha256 = hashlib.sha256(
            "\n".join(f"{d['id']}\t{d['title']}\t{d['content']}" for d in docs).encode()).hexdigest()
        self.bm25 = BM25Plus([tokens(f"{d['title']}\n{d['content']}") for d in docs])
        self.vectors = None
        if vectors_path:
            z = np.load(vectors_path)
            if str(z["corpus_sha256"]) != self.corpus_sha256 or list(z["ids"]) != self.ids:
                raise ValueError("document vectors do not match this knowledge base")
            self.vectors = z["vectors"].astype(np.float32)
        self.family = {}
        for i in self.ids:
            m = DOC_ID.match(i)
            self.family.setdefault(m.group("family") if m else i, []).append(i)

    # ---- ranking -------------------------------------------------------------------------------------
    def _bm25_rank(self, query: str, pool: list[int] | None) -> list[int]:
        s = self.bm25.get_scores(tokens(query))
        idx = pool if pool is not None else range(len(self.ids))
        base = min(s) if len(s) else 0.0
        ranked = sorted((i for i in idx if s[i] > base + 1e-12), key=lambda i: (-s[i], self.ids[i]))
        return ranked[:CANDIDATES]

    def _semantic_rank(self, qvec: np.ndarray | None, pool: list[int] | None) -> list[int]:
        if self.vectors is None or qvec is None:
            return []
        s = self.vectors @ qvec
        idx = pool if pool is not None else range(len(self.ids))
        return sorted(idx, key=lambda i: (-s[i], self.ids[i]))[:CANDIDATES]

    def search(self, query: str, k: int, exclude: set[str] = frozenset(), pool_ids: list[str] | None = None,
               qvec: np.ndarray | None = None) -> list[str]:
        pool = None if pool_ids is None else [self.ids.index(i) for i in pool_ids if i in self.docs]
        lanes = {"bm25": self._bm25_rank(query, pool), "semantic": self._semantic_rank(qvec, pool)}
        score: dict[int, float] = {}
        for lane, ranked in lanes.items():
            for r, i in enumerate(ranked, 1):
                score[i] = score.get(i, 0.0) + WEIGHTS[lane] / (RRF_K + r)
        order = sorted(score, key=lambda i: (-score[i], self.ids[i]))
        return [self.ids[i] for i in order if self.ids[i] not in exclude][:k]

    def query_vector(self, query: str) -> np.ndarray | None:
        if self.vectors is None:
            return None
        return embed([query[:8000]])[0]

    # ---- rendering -----------------------------------------------------------------------------------
    def render(self, doc_id: str, limit: int = MAX_RECORD_CHARS) -> str:
        d = self.docs[doc_id]
        body = d["content"]
        cut = len(body) > limit
        return (f"[{doc_id}] {d['title']}\n{body[:limit]}" + ("\n[... truncated]" if cut else ""))

    def directory(self, category: str | None = None) -> str:
        fams = sorted(self.family)
        if category:
            fams = [f for f in fams if f.startswith(category)]
        lines = [f"{f}  ({len(self.family[f])} documents)" for f in fams]
        return "\n".join(lines) if lines else f"No product_id starts with {category!r}."

    def family_listing(self, product_id: str) -> str:
        ids = self.family.get(product_id)
        if not ids:
            return f"Unknown product_id {product_id!r}. Use browse_product_documents to list product_ids."
        return "\n".join(f"{i}: {self.docs[i]['title']}" for i in ids)


def build_vectors(documents_dir: str, out_path: str) -> None:
    kb = KB(documents_dir, None)
    v = embed([embed_text(kb.docs[i])[:24000] for i in kb.ids])
    np.savez_compressed(out_path, vectors=v.astype(np.float16), ids=np.asarray(kb.ids),
                        corpus_sha256=np.asarray(kb.corpus_sha256), model=np.asarray(EMBED_MODEL))
    print(f"wrote {out_path}: {v.shape}, corpus {kb.corpus_sha256[:12]}")


if __name__ == "__main__":
    # usage: python kb.py <documents dir> <out.npz>   (OpenAI embeddings; writes data/kb_vectors_te3l.npz)
    import sys
    build_vectors(sys.argv[1], sys.argv[2])
