# 07 — Test Plan
Maps SRD FR/NFR (02) → cases. `run_test.py` = smoke/e2e-mock; `tests/` = pytest suite (`test_core.py` TC-01…09, `test_factory_core.py`, `test_framework_completion.py`, `test_soldersight_ref.py`; TC-10 CV gates await the Stage-02 detector).

## 1. Levels
| Level | What | Tool |
|---|---|---|
| Unit | schemas validation, retriever filters, mock verdict rules, indexer match logic | pytest |
| Integration | ingest sample KB → diagnose 3+ detections (memory + Chroma backends) | `run_test.py` + pytest |
| Contract | `DefectDetection`/`DiagnosisReport` JSON vs 04 examples; LLM structured output validates | pydantic |
| CV eval | mAP@0.5, FER, per-class/glare breakdown on held-out set | 05 §4 |
| E2E (app phase) | phone photo/stream → report card; blur/glare retake prompts | manual + device lab |

## 2. Key cases (implement in `tests/test_core.py`)
| ID | Covers | Case → expected |
|---|---|---|
| TC-01 | FR-04 | bbox len≠4 / confidence>1 rejected by pydantic |
| TC-02 | FR-05,09 | bridge@U4 → citations exactly include `BOM-SNV2-U4`; verdict `REWORK_REQUIRED` |
| TC-03 | FR-05,10 | scratch, `nearest_silkscreen=None` → **no** BOM citation; text states not found |
| TC-04 | FR-06 | missing@R12 → IPC citation `IPC-610-MISSING` present |
| TC-05 | FR-07 | each defect retrieves its `LOG-SNV2-*` (019/027/031) |
| TC-06 | FR-15 | detection on unknown `board_id` → empty BOM/logs, IPC still found, report flags gaps (no crash) |
| TC-07 | NFR-03 | no `GEMINI_API_KEY` → mock report, `mode=mock`, still cited |
| TC-08 | NFR-08 | empty KB → report with `No matching records` context, no fabricated pins |
| TC-09 | FR-09 | audit: every citation `source_id` exists in KB; excerpt substring of KB text |
| TC-10 | 05 gates | CV test set: mAP@0.5 ≥0.80, FER <1% (recall-first threshold); escapes listed with cause |

## 3. Acceptance gates (release)
All TC-01..09 pass · `python pcb_rag_core/run_test.py` prints `OK: all 3 mock detections...` · CV gates (TC-10) met or FER risk explicitly waived by quality owner · citations audit (TC-09) on ≥30 sampled live reports = 100% real.

## 4. Regression discipline
KB/doc edits → re-run TC-02..09 (retrieval is data-sensitive). Prompt/model change → re-run citation audit + golden reports for the 3 sample cases. Threshold change → re-run TC-10 full eval, never spot-check.
