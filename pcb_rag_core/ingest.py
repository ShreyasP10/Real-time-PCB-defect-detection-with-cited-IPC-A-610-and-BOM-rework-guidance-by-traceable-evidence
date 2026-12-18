"""Document ingestion: real files -> KB chunks for PCBKnowledgeIndexer.ingest_documents().

Chunking rule (docs/06 §6): one component / one rule / one incident per chunk —
retrieval metadata filters are only useful if chunks are atomic.
  * BOM CSV   -> one `bom` chunk per designator (row may list several, e.g. "R1, R2")
  * PDF/text  -> `ipc_rule`/`repair_log`/`correction` chunks of <= ~1200 chars,
                 split on paragraph boundaries (pypdf lazy-imported for PDFs)
docs/06 §6 status: BOM CSV + PDF/text ingestion implemented; log-export ingestion
reuses docs_from_text with doc_type="repair_log".
"""
import csv, re
from pathlib import Path

_DESIGNATOR_COLS = ("designator", "designators", "ref", "reference", "refdes", "ref_des")
_SPLIT_DES = re.compile(r"[\s,;]+")


def _meta(doc_type, board_id, defect_type, designator):
    return {"doc_type": doc_type, "board_id": board_id,
            "defect_type": defect_type, "designator": designator}


def docs_from_bom_csv(path, board_id: str) -> list[dict]:
    """BOM CSV (header row required, column names case-insensitive) -> bom chunks."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        des_col = next((c for c in reader.fieldnames
                        if c.strip().lower() in _DESIGNATOR_COLS), None)
        if des_col is None:
            raise ValueError(f"{path}: no designator column (looked for {_DESIGNATOR_COLS})")
        docs = []
        for row in reader:
            raw = (row.get(des_col) or "").strip()
            if not raw:
                continue
            cells = []
            for k, v in row.items():
                val = " ".join(v) if isinstance(v, list) else (v or "")
                if k != des_col and str(val).strip():
                    cells.append(f"{(k or 'extra').strip()}: {str(val).strip()}")
            detail = "; ".join(cells)
            for des in (d.strip().upper() for d in _SPLIT_DES.split(raw) if d.strip()):
                docs.append({
                    "id": f"BOM-{board_id}-{des}",
                    "text": f"Designator {des}. {detail}." if detail else f"Designator {des}.",
                    "metadata": _meta("bom", board_id, "any", des),
                })
        return docs


def _paragraph_chunks(text: str, max_chars: int) -> list[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    chunks, cur = [], ""
    for p in (p for p in paras if p):
        if cur and len(cur) + len(p) + 1 > max_chars:
            chunks.append(cur); cur = p
        else:
            cur = f"{cur} {p}".strip()
        while len(cur) > max_chars:  # single over-long paragraph: hard-split
            chunks.append(cur[:max_chars]); cur = cur[max_chars:].strip()
    if cur:
        chunks.append(cur)
    return chunks


def docs_from_text(text: str, *, source_id: str, doc_type: str, board_id: str,
                   defect_type: str, designator: str = "ALL",
                   max_chars: int = 1200) -> list[dict]:
    """Plain text (IPC excerpts, repair-log exports, correction notes) -> chunks."""
    return [{"id": f"{source_id}-{i:03d}", "text": c,
             "metadata": _meta(doc_type, board_id, defect_type, designator)}
            for i, c in enumerate(_paragraph_chunks(text, max_chars), 1)]


def docs_from_pdf(path, *, source_id: str, doc_type: str, board_id: str,
                  defect_type: str, designator: str = "ALL", max_chars: int = 1200) -> list[dict]:
    """PDF (datasheet/IPC excerpt) -> chunks via pypdf (lazy; core stays pydantic-only)."""
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise ImportError("PDF ingestion needs pypdf: pip install pypdf") from e
    text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return docs_from_text(text, source_id=source_id, doc_type=doc_type, board_id=board_id,
                          defect_type=defect_type, designator=designator, max_chars=max_chars)


def docs_from_file(path, *, board_id: str, source_id: str | None = None,
                   doc_type: str = "ipc_rule", defect_type: str = "solder_bridge",
                   designator: str = "ALL") -> list[dict]:
    """Dispatch on suffix: .csv -> BOM chunks; .pdf/.txt/.md -> text chunks."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return docs_from_bom_csv(path, board_id)
    sid = source_id or path.stem.upper().replace("-", "_")
    if path.suffix.lower() == ".pdf":
        return docs_from_pdf(path, source_id=sid, doc_type=doc_type, board_id=board_id,
                             defect_type=defect_type, designator=designator)
    return docs_from_text(path.read_text(encoding="utf-8", errors="ignore"), source_id=sid,
                          doc_type=doc_type, board_id=board_id,
                          defect_type=defect_type, designator=designator)
