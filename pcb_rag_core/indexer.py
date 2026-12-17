"""Metadata-tagged vector store. ChromaDB if installed, else in-memory fallback (same API)."""
import math, re
from collections import Counter


def _tokens(t): return re.findall(r"[a-z0-9]+", t.lower())


class _MemoryCollection:
    """Minimal Chroma-compatible subset: upsert + query(query_texts, n_results, where)."""
    def __init__(self): self.docs = {}  # id -> (text, metadata)

    def upsert(self, ids, documents, metadatas):
        for i, d, m in zip(ids, documents, metadatas): self.docs[i] = (d, m)

    def _match(self, meta, where):
        if not where: return True
        if "$and" in where: return all(self._match(meta, w) for w in where["$and"])
        return all(meta.get(k) == v for k, v in where.items())

    def query(self, query_texts, n_results=2, where=None):
        q, qtok = query_texts[0], Counter(_tokens(query_texts[0]))
        scored = []
        for did, (text, meta) in self.docs.items():
            if not self._match(meta, where): continue
            dtok = Counter(_tokens(text + " " + did))
            score = sum(qtok[t] * dtok.get(t, 0) for t in qtok) / (1 + math.sqrt(sum(dtok.values())))
            scored.append((score, did, text, meta))
        scored.sort(reverse=True)
        top = scored[:n_results]
        return {"ids": [[s[1] for s in top]], "documents": [[s[2] for s in top]],
                "metadatas": [[s[3] for s in top]], "distances": [[1 - s[0] / 10 for s in top]]}


class PCBKnowledgeIndexer:
    def __init__(self, persist_dir: str = "./pcb_chroma_db", use_chroma: bool | None = None):
        self.backend = "memory"
        if use_chroma is not False:
            try:
                import chromadb
                from chromadb.utils import embedding_functions
                client = chromadb.PersistentClient(path=persist_dir)
                self.collection = client.get_or_create_collection(
                    name="pcb_engineering_kb",
                    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                    metadata={"hnsw:space": "cosine"})
                self.backend = "chromadb"
                return
            except Exception as e:
                print(f"[indexer] ChromaDB unavailable ({type(e).__name__}), using in-memory fallback.")
        self.collection = _MemoryCollection()

    def ingest_documents(self, docs: list[dict]) -> int:
        """docs: [{id, text, metadata:{doc_type, board_id, defect_type, designator}}]"""
        self.collection.upsert(ids=[d["id"] for d in docs],
                               documents=[d["text"] for d in docs],
                               metadatas=[d["metadata"] for d in docs])
        return len(docs)
