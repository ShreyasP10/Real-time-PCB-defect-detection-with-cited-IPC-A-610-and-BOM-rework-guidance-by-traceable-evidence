# 09 — Roadmap, Risks & Open Questions
## 1. Phases
| Phase | Deliverable | Exit gate |
|---|---|---|
| **0. Core RAG (done)** | `pcb_rag_core/` + sample KB + mock verification (06 §7) | run_test green, cited reports |
| 1. CV adapter | YOLO+OCR → `DefectDetection` on phone captures; dataset v1 (05) | mAP@0.5/FER measured on held-out set |
| 2. API + phone web | FastAPI `/inspect`, snap-and-inspect UI, report card (FR-12) | E2E on real phone, p95 ≤3 s |
| 3. KB ingestion | BOM CSV + PDF datasheets/IPC + log import (FR-13) | second board onboarded by data only |
| 4. Live stream | WebRTC stream, debounced events, line alerts dashboard | sustained real-time, no per-frame LLM cost |
| 5. Hardening | Docker, monitoring/FER alerts (08), multi-shop KB | citation audit 100% on sample |

Next build order: **Phase 1 vs 3 is the open choice** — CV adapter unblocks real detections; ingestion unblocks real advice on real boards. Either plugs into the frozen contract.

## 2. Risks
| Risk | Impact | Mitigation |
|---|---|---|
| Glare/blur frames mimic defects | false alarms, or missed defects (FER↑) | diffuse light, focus lock, blur reject, glare negatives (05 §5) |
| Tiny defects few px in full frame | FER↑ | 4K crop/tiling, macro lens, recall-first threshold |
| KB wrong/incomplete (wrong pinout!) | confident wrong rework | atomic chunks, engineer-reviewed KB, citations, "not found" escalation |
| LLM invents clause/pin | technician harm, scrap | structured output, temp 0.1, grounding prompt, citation audit (TC-09) |
| Public datasets ≠ shop boards | mAP collapse in prod | own phone dataset mandatory (05 §2), eval on shop boards |
| IPC excerpts ≠ licensed standard | false pass/fail sign-off | validate excerpts with quality owner before production use |

## 3. Open questions (need owner answers)
1. First target board + who supplies BOM/logs/photos?
2. Accuracy bar sign-off: is FER <1% / mAP ≥0.80 right for the shop's risk?
3. Server on LAN vs cloud (photo privacy, latency, cost)?
4. Live stream needed at MVP, or snap-and-inspect enough?
