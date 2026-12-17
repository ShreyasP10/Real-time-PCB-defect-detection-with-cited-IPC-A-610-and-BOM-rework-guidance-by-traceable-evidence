# 01 — PRD: Product Requirements Document
Real-Time PCB & Surface Defect Inspection with RAG · v1.0 · 2026-12-17

## 1. Problem
On fast electronics assembly/repair lines, visual PCB inspection is manual (magnifying lamp, eye fatigue, slow, inconsistent). Tiny physical defects ship broken boards. Existing detectors only say *"solder_bridge 94%"* — they don't explain **which part, which standard, why it happened, or how to fix it**.

## 2. Defects in scope (v1)
| Defect | Looks like | Failure mode |
|---|---|---|
| `solder_bridge` | solder blob/thread joining adjacent pins | short circuit, fried chips |
| `missing_component` | empty pads where R/C/IC should sit | open circuit, failed functional test |
| `hairline_scratch` | thin gouge over coating/traces | open circuit, corrosion exposure |

Out of scope v1: AOI replacement for high-volume SMT lines, electrical test, X-ray/BGA hidden joints, autocorrection/repair robotics.

## 3. Users
- **Technician (primary):** snaps/streams board on phone, needs pass/rework verdict + fix steps in < few seconds.
- **Quality engineer:** IPC-A-610 verdicts, citations, recurrence/line alerts.
- **Line operator:** flags repeat defects (e.g. stencil/feeder issues) before batch ships.

## 4. Solution
Phone-based (low-cost, portable: repair shops, labs, small-batch) CV + RAG:
1. Capture (live stream or snap photo) → 2. YOLO + OCR → `DefectDetection` → 3. Core RAG (`pcb_rag_core/`) → 4. `DiagnosisReport` on phone. See README diagram.

Detector alone is commodity; **differentiator = grounded, cited engineering report** (component identity, IPC rule, root cause, rework steps).

## 5. Goals & success metrics
| Goal | Metric | Target (v1 gate) |
|---|---|---|
| Find & locate defects accurately | **mAP@0.5** (mean AP at IoU≥0.5, per class then averaged) | ≥ 0.80 on held-out test set |
| Never ship broken boards | **False Escape Rate** = defective boards passed / all defective boards | < 1% target; every escape is a release-blocking bug |
| Don't bottleneck line | End-to-end latency (frame→report) | CV ≤ 100 ms/frame local; RAG report ≤ 3 s p95 (async allowed for live stream) |
| Trustworthy advice | % reports with ≥1 verifiable citation | 100% (no citation → no verdict, human review) |
| Portable | Runs from phone camera + laptop/cloud backend, no factory AOI rig | works on mid-range Android/iOS browser |

Preference order: **False Escape Rate ≫ mAP > latency > report polish.** A false alarm costs a second human look; a false escape ships a broken product.

## 6. Key constraints / pain points
- Tiny defects: bridges/scratches may be a few pixels in a full-board frame → need high-res crop / tiling, macro distance.
- Glare: shiny solder reflects light, mimics bridges/scratches → diffuse lighting, flash OFF, augmentation.
- Phone camera: autofocus hunting, blur <8–10 cm → lock focus, clip-on macro lens or 4K crop.
- Speed: must run in real time without slowing throughput.

## 7. MVP scope (this repo)
**In:** `pcb_rag_core/` (schemas, indexer, multi-facet retriever, grounded engine, mock mode, sample KB), datasets/model plan, API contract.
**Next:** YOLO+OCR adapter, FastAPI `/inspect`, phone web client, BOM CSV + PDF datasheet ingestion.

## 8. Assumptions & open questions
- Boards have readable silkscreen designators (U4, R12…) or a board_id (QR/manual entry) — else BOM lookup degrades gracefully ("not found in BOM").
- IPC-A-610 excerpts in KB are summaries; shop must validate against licensed standard before production sign-off.
- Open: which board(s) is the first real target? Who owns repair-log corpus? On-device vs server CV budget?
