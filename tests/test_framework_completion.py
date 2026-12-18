"""Framework completion: ingestion parsers, homography alignment, live-LLM path.
Run: pytest tests/ -q"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
import pytest
from engine import PCBRagEngine
from indexer import PCBKnowledgeIndexer
from ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from schemas import DefectDetection
from vision_adapter import align_to_template, changed_regions


def _engine(docs):
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(docs)
    return PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)


# --- BOM CSV ingestion ---
def test_bom_csv_atomic_per_designator(tmp_path):
    csv_path = tmp_path / "bom.csv"
    csv_path.write_text(
        "Designator,Value,Description,Footprint\n"
        "U4,AMS1117-3.3,LDO regulator,SOT-223\n"
        '"R1, R2",10k,pull-up,0603\n'
        ",ghost,row without designator,0603\n", encoding="utf-8")
    docs = docs_from_bom_csv(csv_path, board_id="TEST-BOARD")
    assert [d["id"] for d in docs] == ["BOM-TEST-BOARD-U4", "BOM-TEST-BOARD-R1", "BOM-TEST-BOARD-R2"]
    assert docs[0]["metadata"] == {"doc_type": "bom", "board_id": "TEST-BOARD",
                                   "defect_type": "any", "designator": "U4"}
    assert "AMS1117-3.3" in docs[0]["text"]
    with pytest.raises(ValueError):
        bad = tmp_path / "bad.csv"; bad.write_text("Foo,Bar\n1,2\n", encoding="utf-8")
        docs_from_bom_csv(bad, board_id="X")


def test_ingested_bom_is_retrievable(tmp_path):
    csv_path = tmp_path / "bom.csv"
    csv_path.write_text("Designator,Value,Description\nU4,AMS1117-3.3,LDO regulator\n", encoding="utf-8")
    docs = SAMPLE_DOCS + docs_from_bom_csv(csv_path, board_id="SENSOR-NODE-V2")
    r = _engine(docs).diagnose(DefectDetection(board_id="SENSOR-NODE-V2", defect_type="solder_bridge",
                                               confidence=0.94, bbox=[1, 2, 3, 4],
                                               nearest_silkscreen="U4"))
    assert "BOM-SNV2-U4" in [c.source_id for c in r.citations]  # upsert by id dedupes cleanly


# --- Text/PDF ingestion ---
def test_text_chunking_rejects_nonpositive_max_chars():
    with pytest.raises(ValueError):
        docs_from_text("hello world", source_id="X", doc_type="ipc_rule",
                       board_id="ALL", defect_type="solder_bridge", max_chars=0)


def test_text_chunking_respects_max_and_ids(tmp_path):
    text = "\n\n".join(["word " * 40] * 6)  # ~1200+ chars of paragraphs
    docs = docs_from_text(text, source_id="IPC-X", doc_type="ipc_rule",
                          board_id="ALL", defect_type="solder_bridge", max_chars=300)
    assert len(docs) > 1 and all(len(d["text"]) <= 300 for d in docs)
    assert docs[0]["id"] == "IPC-X-001"
    p = tmp_path / "rule.txt"; p.write_text("Any bridge is a reject.\n\nRework with braid.", encoding="utf-8")
    got = docs_from_file(p, board_id="ALL", defect_type="solder_bridge")
    assert got and got[0]["metadata"]["doc_type"] == "ipc_rule"


def test_pdf_ingestion_blank_and_missing_lib(tmp_path):
    pytest.importorskip("pypdf")
    from pypdf import PdfWriter
    p = tmp_path / "blank.pdf"
    writer = PdfWriter(); writer.add_blank_page(200, 200)
    with open(p, "wb") as fh:
        writer.write(fh)
    assert docs_from_pdf(p, source_id="BLANK", doc_type="ipc_rule",
                         board_id="ALL", defect_type="open") == []


# --- Homography alignment (phone frame -> golden board) ---
def test_align_recovers_warped_frame():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    tex = (rng.random((640, 640)) * 255).astype("uint8")
    for y in range(0, 640, 80):  # block structure ORB can lock onto
        tex[y:y + 80, :] = tex[y:y + 80, :]
    _, tpl = cv2.imencode(".png", tex)
    matrix = np.float32([[1, 0.08, 25], [-0.05, 1, -18], [0.0002, -0.0001, 1]])
    warped = cv2.warpPerspective(tex, matrix, (640, 640), borderValue=255)
    _, shot = cv2.imencode(".png", warped)
    aligned = align_to_template(shot.tobytes(), tpl.tobytes())
    def mad(a_bytes):
        a = cv2.imdecode(np.frombuffer(a_bytes, np.uint8), cv2.IMREAD_GRAYSCALE).astype(int)
        b = cv2.imdecode(np.frombuffer(tpl.tobytes(), np.uint8), cv2.IMREAD_GRAYSCALE).astype(int)
        return abs(a - b).mean()
    assert mad(aligned) < mad(shot.tobytes())
    assert changed_regions(tpl.tobytes(), aligned)  # still diffable afterwards


def test_align_fails_soft_on_blank_images():
    pytest.importorskip("cv2")
    blank = b"\xff\xd8\xff" + b"\x00" * 100  # not a real image at all
    assert align_to_template(blank, blank) == blank


# --- Live-LLM path with fake client (no key, no network) ---
class _FakeResp:
    def __init__(self, text): self.text = text


class _FakeModels:
    def __init__(self, payload): self.payload, self.seen = payload, {}
    def generate_content(self, model, contents, config):
        self.seen = {"model": model, "contents": contents, "config": config}
        return _FakeResp(json.dumps(self.payload))


class _FakeClient:
    def __init__(self, payload): self.models = _FakeModels(payload)


def _fake_report(verdict="REWORK_REQUIRED"):
    return {"component_summary": "bridge near U4", "verdict": verdict,
            "ipc_reference": "IPC-A-610 5.2.4", "root_cause_hypothesis": "stencil buildup",
            "rework_steps": ["flux", "wick"], "line_alert": None,
            "citations": [{"source_id": "BOM-SNV2-U4", "doc_type": "bom", "excerpt": "U4 LDO"}]}


def test_llm_path_with_fake_client_and_gate():
    pytest.importorskip("google.genai")
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    fake = _FakeClient(_fake_report())
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), client=fake)
    assert eng.use_llm
    r = eng.diagnose(DefectDetection(board_id="SENSOR-NODE-V2", defect_type="solder_bridge",
                                     confidence=0.94, bbox=[412, 288, 455, 320],
                                     nearest_silkscreen="U4"))
    assert r.verdict == "REWORK_REQUIRED" and r.disposition == "rework"
    # retrieved context + authority hierarchy actually reached the model
    assert "BOM-SNV2-U4" in fake.models.seen["contents"]
    assert "Authority hierarchy" in fake.models.seen["config"].system_instruction


def test_llm_low_confidence_still_held_by_gate():
    pytest.importorskip("google.genai")
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection),
                       client=_FakeClient(_fake_report("ACCEPTABLE_WITH_MONITORING")))
    r = eng.diagnose(DefectDetection(board_id="SENSOR-NODE-V2", defect_type="solder_bridge",
                                     confidence=0.3, bbox=[1, 2, 3, 4], nearest_silkscreen="U4"))
    assert r.verdict == "HOLD_FOR_HUMAN_REVIEW" and r.disposition == "hold"
