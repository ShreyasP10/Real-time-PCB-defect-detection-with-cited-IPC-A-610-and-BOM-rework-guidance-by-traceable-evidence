"""TC-01..09 from docs/07_Test_Plan.md. Run: pytest tests/ -q  (needs only pydantic)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
import pytest
from pydantic import ValidationError
from indexer import PCBKnowledgeIndexer
from retriever import PCBContextRetriever
from engine import PCBRagEngine
from schemas import DefectDetection
from sample_kb import SAMPLE_DOCS


@pytest.fixture(scope="module")
def engine():
    idx = PCBKnowledgeIndexer(use_chroma=False)
    idx.ingest_documents(SAMPLE_DOCS)
    return PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)


def det(**kw):
    base = dict(board_id="SENSOR-NODE-V2", defect_type="solder_bridge", confidence=0.94,
                bbox=[412, 288, 455, 320], nearest_silkscreen="U4")
    return DefectDetection(**{**base, **kw})


def test_tc01_schema_validation():
    with pytest.raises(ValidationError): det(confidence=1.5)
    with pytest.raises(ValidationError): det(bbox=[1, 2])


def test_tc02_bridge(engine):
    r = engine.diagnose(det())
    assert r.verdict == "REWORK_REQUIRED"
    assert {c.source_id for c in r.citations} >= {"BOM-SNV2-U4", "IPC-610-BRIDGE", "LOG-SNV2-019"}


def test_tc03_no_designator_no_bom(engine):
    r = engine.diagnose(det(defect_type="hairline_scratch", nearest_silkscreen=None))
    assert all(c.doc_type != "bom" for c in r.citations)
    assert "not found in the BOM" in r.component_summary


def test_tc04_missing_r12(engine):
    r = engine.diagnose(det(defect_type="missing_component", nearest_silkscreen="R12", bbox=[1, 2, 3, 4]))
    assert {c.source_id for c in r.citations} >= {"BOM-SNV2-R12", "IPC-610-MISSING", "LOG-SNV2-027"}


def test_tc06_unknown_board_no_crash(engine):
    r = engine.diagnose(det(board_id="NOPE-V9"))
    assert "IPC-610-BRIDGE" in [c.source_id for c in r.citations]  # IPC is board-agnostic
    assert all(c.doc_type != "bom" for c in r.citations)


def test_tc09_citations_real(engine):
    kb = {d["id"]: d["text"] for d in SAMPLE_DOCS}
    for d in (det(), det(defect_type="missing_component", nearest_silkscreen="R12")):
        for c in engine.diagnose(d).citations:
            assert c.source_id in kb and c.excerpt[:40] in kb[c.source_id]
