# 04 — API Specification
Contract source of truth: `pcb_rag_core/schemas.py`. HTTP layer is future FastAPI work; shapes below are frozen so phone/CV can be built against them now.

## 1. Schemas
```jsonc
// DefectDetection (CV/OCR -> RAG)          // DiagnosisReport (RAG -> app)
{ "board_id": "SENSOR-NODE-V2",             { "component_summary": "solder_bridge (conf 0.94) near U4. U4: AMS1117-3.3 LDO...",
  "defect_type": "solder_bridge",             "verdict": "REWORK_REQUIRED",   // REJECT | REWORK_REQUIRED | ACCEPTABLE_WITH_MONITORING
  "confidence": 0.94,                         "ipc_reference": "IPC-A-610 5.2.4 ...",
  "bbox": [412, 288, 455, 320],               "root_cause_hypothesis": "stencil paste buildup ... 330C wick ...",
  "nearest_silkscreen": "U4",                 "rework_steps": ["apply flux", "wick 2.0mm @330C", "clean IPA", "verify >10k ohm"],
  "frame_source": "phone_stream",             "line_alert": "recurring ... check process",   // nullable
  "image_id": "optional-ref" }                "citations": [{"source_id":"BOM-SNV2-U4","doc_type":"bom","excerpt":"..."}] }
```
Rules: `confidence ∈ [0,1]`; `bbox` = `[x1,y1,x2,y2]` pixels, `x2>x1, y2>y1`; `defect_type ∈ {solder_bridge, missing_component, hairline_scratch}`; `nearest_silkscreen` nullable (OCR miss ≠ error).

## 2. Endpoints (FastAPI, to implement)
| Method & path | Input | Output | Notes |
|---|---|---|---|
| `POST /inspect` | multipart: image + `board_id` (or JSON `DefectDetection` in dev/mock mode) | `DiagnosisReport` (+ `mode: live\|mock`, `latency_ms`) | runs CV+OCR → `engine.diagnose()`; one detection per call in MVP, list wrapper later |
| `GET /health` | — | `{status, kb_docs, backend, llm_mode}` | backend = `chromadb\|memory` |
| `POST /kb/ingest` | `{docs:[{id,text,metadata}]}` | `{ingested:n}` | same shape as `indexer.ingest_documents()`; admin-only |
| `WS /stream` (live) | phone WebRTC/RTSP frames | per-frame `DefectDetection` events; `DiagnosisReport` only on stable detection (debounce ~5 frames) | avoids LLM call per frame (cost/latency) |

Live-stream rule: CV runs per frame; RAG runs **once per confirmed defect event**, not per frame.

**Security requirements before the app layer ships:** `POST /kb/ingest` and any corrections-ledger writes **must require authentication** (unauthenticated KB writes = poisoned rework advice at scale); report text (`rework_steps`, `line_alert`, summaries) must be rendered as plain text, never HTML (stored-XSS via KB/LLM-controlled text).

## 3. Errors
| HTTP | Case | Body |
|---|---|---|
| 400 | invalid `DefectDetection` (pydantic) / unreadable image | `{error, detail}` |
| 404 | unknown `board_id` in KB | report still returned with "not found in BOM" + `line_alert`, **not** a hard fail (FR-10) — choose one behavior at API implementation and test it |
| 502/503 | LLM/vector backend down | mock-mode report + `mode=mock` (NFR-03), never silent pass |
| 413 | image too large | ask for cropped/≤4K frame |

**Invariant:** the API never returns `verdict=PASS/ACCEPT` implicitly. No detection ⇒ `"verdict": null, "detections": []` at CV layer; a low-confidence detection is surfaced for human review, not dropped (protects False Escape Rate).

## 4. Example (verified by `run_test.py`)
Mock detection `solder_bridge @ [412,288,455,320], U4, 0.94` → `REWORK_REQUIRED`, citations `[BOM-SNV2-U4, IPC-610-BRIDGE, LOG-SNV2-019]`, steps: flux → 2.0mm braid @330 °C → IPA → verify >10 kΩ 3.3 V↔GND.
