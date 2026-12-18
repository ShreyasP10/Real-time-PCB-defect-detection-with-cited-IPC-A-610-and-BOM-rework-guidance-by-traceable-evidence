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


# --- CPL (pick-and-place) ingestion: KiCad / Altium / JLCPCB coordinate files ---
_X_COLS = ("mid x", "posx", "pos x", "center-x(mm)", "center-x", "x_mm", "x")
_Y_COLS = ("mid y", "posy", "pos y", "center-y(mm)", "center-y", "y_mm", "y")
_LAYER_COLS = ("layer", "side")
_ROT_COLS = ("rotation", "rot")
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+")


def _parse_mm(raw) -> float:
    """'42.5mm'->42.5, '12.3 mm'->12.3, '1.0 in'->25.4, '500 mil'->12.7."""
    m = _NUM_RE.search(str(raw or ""))
    if not m:
        raise ValueError(f"Cannot parse coordinate from {raw!r}")
    val, low = float(m.group(0)), str(raw).lower()
    if "mm" in low:
        return val
    if "mil" in low:
        return val * 0.0254
    if re.search(r"\bin\b|inch", low):
        return val * 25.4
    return val


def ingest_cpl_csv(path, board_id: str) -> list[dict]:
    """Pick-and-Place CSV -> ComponentPlacement dicts (feed SpatialBOMMapper)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        norm = {c.strip().lower(): c for c in reader.fieldnames if c}
        des_c = next((norm[k] for k in _DESIGNATOR_COLS if k in norm), None)
        x_c = next((norm[k] for k in _X_COLS if k in norm), None)
        y_c = next((norm[k] for k in _Y_COLS if k in norm), None)
        if not (des_c and x_c and y_c):
            raise ValueError(f"{path}: CPL CSV needs designator, X, and Y columns")
        layer_c = next((norm[k] for k in _LAYER_COLS if k in norm), None)
        rot_c = next((norm[k] for k in _ROT_COLS if k in norm), None)
        placements = []
        for row in reader:
            des = (row.get(des_c) or "").strip().upper()
            if not des:
                continue
            raw_layer = (row.get(layer_c) or "top").strip().lower() if layer_c else "top"
            placements.append({
                "board_id": board_id, "designator": des,
                "x_mm": _parse_mm(row[x_c]), "y_mm": _parse_mm(row[y_c]),
                "layer": "bottom" if raw_layer.startswith("b") else "top",
                "rotation_deg": _parse_mm(row.get(rot_c) or "0") if rot_c else 0.0,
            })
        return placements
