"""Standalone harness: simulates phone/YOLO detections. Works offline (mock LLM) or with GEMINI_API_KEY.
Run from repo root:  python pcb_rag_core/run_test.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indexer import PCBKnowledgeIndexer
from retriever import PCBContextRetriever
from engine import PCBRagEngine
from schemas import DefectDetection
from sample_kb import SAMPLE_DOCS

CASES = [
    DefectDetection(board_id="SENSOR-NODE-V2", defect_type="solder_bridge", confidence=0.94,
                    bbox=[412, 288, 455, 320], nearest_silkscreen="U4"),
    DefectDetection(board_id="SENSOR-NODE-V2", defect_type="missing_component", confidence=0.88,
                    bbox=[120, 140, 160, 175], nearest_silkscreen="R12"),
    DefectDetection(board_id="SENSOR-NODE-V2", defect_type="hairline_scratch", confidence=0.81,
                    bbox=[300, 400, 520, 415], nearest_silkscreen=None),
]

if __name__ == "__main__":
    indexer = PCBKnowledgeIndexer()
    print(f"Backend: {indexer.backend} | ingested: {indexer.ingest_documents(SAMPLE_DOCS)} docs")
    engine = PCBRagEngine(PCBContextRetriever(indexer.collection))
    print(f"LLM mode: {'GEMINI' if engine.use_llm else 'MOCK (set GEMINI_API_KEY for live)'}")
    for det in CASES:
        rep = engine.diagnose(det)
        assert rep.citations, f"No citations for {det.defect_type} — retrieval failed"
        print("\n" + "=" * 72)
        print(f">>> {det.defect_type} near {det.nearest_silkscreen} -> {rep.verdict} | citations: {[c.source_id for c in rep.citations]}")
        print(rep.model_dump_json(indent=2))
    print("\nOK: all 3 mock detections produced grounded reports.")
