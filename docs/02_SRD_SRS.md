# 02 — SRD/SRS: System & Software Requirements Document
v1.0 · IDs are stable — test cases (07) and modules (03) reference them.

## 1. System context
Phone (capture/display only) → backend (CV + OCR + Core RAG) → vector KB (BOM, IPC rules, repair logs). Phone never runs the LLM or vector DB (v1).

## 2. Functional requirements
| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Accept board frame via (a) live stream (WebRTC/RTSP) and (b) single photo upload | Must |
| FR-02 | Detect `solder_bridge` / `missing_component` / `hairline_scratch` with bbox + confidence per defect | Must |
| FR-03 | Read nearest silkscreen designator via OCR (e.g. `U4`); tolerate unreadable → `null` | Must |
| FR-04 | Emit `DefectDetection` JSON exactly per `schemas.py` (see 04_API_Spec) | Must |
| FR-05 | Retrieve BOM entry by `(board_id, designator)` — never guess component when absent | Must |
| FR-06 | Retrieve IPC-A-610 rule by `defect_type` for pass/rework/reject criteria | Must |
| FR-07 | Retrieve historical repair logs by `(board_id, defect_type[, designator])` | Must |
| FR-08 | Synthesize `DiagnosisReport`: verdict, IPC reference, root cause, rework steps, citations | Must |
| FR-09 | Every factual claim traceable: `citations[]` with `source_id` + `doc_type` from retrieved docs | Must |
| FR-10 | No-citation / no-BOM case → explicit "not found" + escalate to human, never invent pins/voltages/clauses | Must |
| FR-11 | Recurrence alert when same `(board_id, defect_type)` repeats in logs/short window | Should |
| FR-12 | Render report card on phone: verdict banner, component, rule, fix steps, citations, "view repair guide" | Must (app phase) |
| FR-13 | Ingest KB docs (BOM CSV, datasheet/IPC PDF, logs) into metadata-tagged chunks | Should (post-MVP) |
| FR-14 | Log every detection+report (board, bbox, crop ref, verdict, citations) for FER/mAP audit | Must |
| FR-15 | Support multiple boards: KB partitioned by `board_id`; IPC rules shared (`board_id=ALL`) | Must |

## 3. Non-functional requirements
| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Latency | CV ≤100 ms/frame; `/inspect` RAG p95 ≤3 s excl. upload |
| NFR-02 | Accuracy gates | mAP@0.5 ≥0.80; False Escape Rate <1% on test set (05) |
| NFR-03 | Degraded mode | No API key / LLM down → deterministic mock report (still cited), flagged `mode=mock` |
| NFR-04 | Portability | Single command `python pcb_rag_core/run_test.py`; no GPU needed for RAG core |
| NFR-05 | Security/secrets | API keys only via env (`GEMINI_API_KEY`); never committed; KB/board data not sent to LLM beyond retrieved excerpts |
| NFR-06 | Explainability | 100% reports carry citations; excerpts ≤240 chars shown to technician |
| NFR-07 | Extensibility | New defect class = new literal + KB docs + retrain; new board = new `board_id` docs, zero code change |
| NFR-08 | Robust retrieval | Missing facet returns empty (not error); partial context still produces report with disclosed gaps |

## 4. Inputs / outputs
- **In:** image frame (phone), `board_id`, optional stream FPS.
- **Mid (contract):** `DefectDetection{board_id, defect_type, confidence, bbox[4], nearest_silkscreen, frame_source}`.
- **Out:** `DiagnosisReport{component_summary, verdict, ipc_reference, root_cause_hypothesis, rework_steps[], line_alert?, citations[]}`.

## 5. Constraints & assumptions
Phone as thin client; backend on laptop/server (LAN) or cloud. Lighting/focus are **operator-controlled risks** (see 05 §5) — software cannot fix a blurred/glared frame, it must flag low-confidence rather than pass silently (protects FER).

## 6. Acceptance
Release gate = all Must FRs tested (07), mAP/FER gates (05), `run_test.py` green, zero fabricated citations in audit sample.
