"""Metadata-tagged vector store. ChromaDB if installed, else in-memory fallback (same API)."""
import logging, math, os, re
from collections import Counter
from pathlib import Path

try:
    from schemas import KBDocument
except ImportError:
    from .schemas import KBDocument

logger = logging.getLogger(__name__)


def _tokens(t): return re.findall(r"[a-z0-9]+", str(t).lower())


def _resolve_persist_dir(persist_dir: str | None) -> Path:
    """Explicit arg > $CHROMA_PERSIST_DIR > <repo-root>/pcb_chroma_db (CWD-independent)."""
    if persist_dir:
        return Path(persist_dir).expanduser()
    env = os.getenv("CHROMA_PERSIST_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "pcb_chroma_db"


class _MemoryCollection:
    """Minimal Chroma-compatible subset: upsert + query(query_texts, n_results, where)."""
    def __init__(self): self.docs = {}  # id -> (text, metadata)

    def upsert(self, ids, documents, metadatas):
        if not (len(ids) == len(documents) == len(metadatas)):
            raise ValueError(
                f"upsert length mismatch: ids={len(ids)}, documents={len(documents)}, metadatas={len(metadatas)}")
        for i, d, m in zip(ids, documents, metadatas):
            if i in self.docs:
                logger.warning("upsert overwriting existing doc id=%r", i)
            self.docs[i] = (d, m)

    def _match(self, meta, where):
        if not where: return True
        meta = meta or {}
        for k, v in where.items():
            if k == "$and":
                if not all(self._match(meta, w) for w in v): return False
            elif k == "$or":
                if not any(self._match(meta, w) for w in v): return False
            elif isinstance(v, dict):  # per-field operators: $in/$nin/$eq/$ne
                unknown = set(v) - {"$in", "$nin", "$eq", "$ne"}
                if not v or unknown:
                    raise ValueError(f"unsupported filter operator(s) for {k!r}: {v!r}")
                actual = meta.get(k)
                if "$in" in v:
                    if isinstance(v["$in"], (str, bytes)):
                        raise ValueError(f"$in for {k!r} expects a collection, got {type(v['$in']).__name__}")
                    if actual not in v["$in"]: return False
                if "$nin" in v:
                    if isinstance(v["$nin"], (str, bytes)):
                        raise ValueError(f"$nin for {k!r} expects a collection, got {type(v['$nin']).__name__}")
                    if actual in v["$nin"]: return False
                if "$eq" in v and actual != v["$eq"]: return False
                if "$ne" in v and actual == v["$ne"]: return False
            elif meta.get(k) != v:
                return False
        return True

    def query(self, query_texts, n_results=2, where=None):
        if not query_texts:
            raise ValueError("query_texts must contain at least one query")
        if n_results < 0:
            raise ValueError(f"n_results must be >= 0, got {n_results}")
        qtok = Counter(_tokens(query_texts[0]))
        scored = []
        for did, (text, meta) in self.docs.items():
            if not self._match(meta, where): continue
            dtok = Counter(_tokens(text + " " + did))
            score = sum(qtok[t] * dtok.get(t, 0) for t in qtok) / (1 + math.sqrt(sum(dtok.values())))
            scored.append((score, did, text, meta))
        scored.sort(key=lambda s: s[0], reverse=True)
        top = scored[:n_results]
        return {"ids": [[s[1] for s in top]], "documents": [[s[2] for s in top]],
                "metadatas": [[s[3] for s in top]],
                "distances": [[max(0.0, 1 - s[0] / 10) for s in top]]}


class PCBKnowledgeIndexer:
    def __init__(self, persist_dir: str | None = None, use_chroma: bool | None = None):
        self.backend = "memory"
        self.persist_dir = _resolve_persist_dir(persist_dir)
        if use_chroma is not False:
            try:
                import chromadb
                from chromadb.utils import embedding_functions
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(self.persist_dir))
                self.collection = client.get_or_create_collection(
                    name="pcb_engineering_kb",
                    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
                    metadata={"hnsw:space": "cosine"})
                self.backend = "chromadb"
                return
            except Exception as e:
                if use_chroma is True:  # caller explicitly demanded persistent ChromaDB
                    raise RuntimeError(
                        f"ChromaDB requested (use_chroma=True) but unavailable: "
                        f"{type(e).__name__}: {e}. Install chromadb + sentence-transformers, "
                        f"or pass use_chroma=False/None for the in-memory backend."
                    ) from e
                # Auto mode: fall back LOUDLY — in-memory KB is not persistent across restarts.
                logger.warning("ChromaDB unavailable (%s: %s); using IN-MEMORY fallback — "
                               "KB will NOT persist. Install chromadb + sentence-transformers "
                               "(DefaultEmbeddingFunction dependency) for persistent KB.",
                               type(e).__name__, e)
        else:
            logger.info("In-memory backend selected (use_chroma=False) — KB will NOT persist.")
        self.collection = _MemoryCollection()

    def ingest_documents(self, docs: list[dict]) -> int:
        """docs: [{id, text, metadata:{doc_type, board_id, defect_type, designator}}]

        Each doc is validated/normalized via KBDocument (required metadata keys,
        board_id upper-cased, designator upper-cased, doc/defect types lower-cased)
        so retrieval filters match regardless of caller casing. Raises
        pydantic.ValidationError with the offending doc context on bad input.
        """
        if not docs:
            return 0
        deduped: dict[str, dict] = {}
        for d in docs:
            doc = KBDocument.model_validate(d)
            if doc.id in deduped:
                logger.warning("ingest_documents overwriting duplicate id=%r within batch", doc.id)
            deduped[doc.id] = {"id": doc.id, "text": doc.text, "metadata": doc.metadata}
        validated = list(deduped.values())
        self.collection.upsert(ids=[d["id"] for d in validated],
                               documents=[d["text"] for d in validated],
                               metadatas=[d["metadata"] for d in validated])
        return len(validated)
