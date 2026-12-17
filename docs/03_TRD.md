# 03 — TRD: Technical Requirements & Design (HLD + LLD)
v1.0 · Implements PRD (01) under SRD IDs (02). **Core RAG below is implemented** in `pcb_rag_core/`; CV/phone/API are designed interfaces.

## 1. HLD — architecture (4 stages)
```mermaid
flowchart LR
  P["Phone<br/>capture + display"] -->|"frame (WebRTC/RTSP or POST /inspect)"| CV["Vision+OCR<br/>YOLO11/RT-DETR + PaddleOCR"]
  CV -->|"DefectDetection JSON"| API["FastAPI (future)<br/>POST /inspect"]
  API --> RAG["Core RAG Engine<br/>pcb_rag_core/"]
  RAG -->|"DiagnosisReport JSON"| API
  API --> P
  subgraph KB["Knowledge base (ChromaDB)"]
    B["BOM & schematics"] ~~~ I["IPC-A-610 rules"] ~~~ L["Repair logs"]
  end
  RAG --> KB
```

## 2. Technology choices (with fallback)
| Layer | Choice | Why / fallback |
|---|---|---|
| Detector | YOLOv8/YOLO11 or RT-DETR (Ultralytics) | real-time, small-defect tiling support; benchmark both (05) |
| OCR | PaddleOCR | silkscreen text (U4/R12) near bbox |
| Vector DB | ChromaDB (`pcb_engineering_kb`, cosine) | metadata filters are the product; **fallback: in-memory collection** (same API) so core runs without install |
| LLM | Gemini 2.5 Flash, structured JSON (`response_schema=DiagnosisReport`, temp 0.1) | grounded synthesis; **fallback: deterministic mock** when `GEMINI_API_KEY` unset/down |
| API (future) | FastAPI + uvicorn | wraps `engine.diagnose()` in one endpoint (04) |
| Phone | mobile web app (no store install) | WebRTC live view / photo upload |

## 3. LLD — module map ↔ FR IDs
```
pcb_rag_core/
  schemas.py    DefectDetection / DiagnosisReport / Citation / KBDocument   FR-04,08,09
  indexer.py    PCBKnowledgeIndexer: upsert docs+metadata (Chroma|memory)   FR-05..07,13,15
  retriever.py  PCBContextRetriever: 3 filtered lookups per detection       FR-05,06,07,11
  engine.py     PCBRagEngine: Gemini structured | mock; citations enforced  FR-08,09,10 / NFR-03
  sample_kb.py  9 starter docs (board SENSOR-NODE-V2): 3 BOM, 3 IPC, 3 logs
  run_test.py   harness: 3 mock detections -> 3 cited reports (asserts citations)
tests/          (see 07_Test_Plan.md)
docs/           this set
```
Future modules (same contracts, no core change): `cv_adapter/` (YOLO→nearest-silkscreen→`DefectDetection`), `api/main.py` (`POST /inspect`), `ingest/` (CSV/PDF → KB docs).

## 4. Core data-flow (per detection)
1. `retrieve(detection)` → `{bom, ipc_rules, repair_logs}` (filters in 06).
2. Format context with `source_id + metadata + text` per hit; empty facet → literal `No matching records found.`
3. LLM (temp 0.1, JSON schema) **or** mock excerptor; mock never synthesizes facts beyond retrieved text.
4. Validate `DiagnosisReport` (pydantic); reject/flag if citations empty (FR-09/10).

## 5. Key design decisions
- **JSON contract is the seam:** vision and RAG evolve independently; either side can be mocked (run_test mocks vision; memory backend mocks Chroma; mock engine mocks LLM).
- **Multi-facet > single search:** one broad query `"solder bridge near U4"` returns wrong-board U4 entries and misses IPC thresholds. Three filtered lookups fix both (06).
- **No designator ⇒ no BOM hit** (explicit empty, not top-2 guess) — prevents `U4` hallucinating onto a random scratch.
- **Verdict lives in KB+LLM, not CV:** detector says *what/where*; IPC doc + LLM say *reject/rework/monitor*.

## 6. Non-functional mapping
NFR-01 latency ← CV budget (05) + single indexed queries; NFR-03 ← mock fallback; NFR-05 ← env-only keys; NFR-07 ← `board_id`-partitioned KB.
