# PCB Defect Inspection + RAG — Documentation Index

| # | Doc | Audience / purpose |
|---|---|---|
| 01 | [PRD](01_PRD.md) | Product: problem, users, scope, success metrics |
| 02 | [SRD / SRS](02_SRD_SRS.md) | System & software requirements (FR/NFR with IDs) |
| 03 | [TRD](03_TRD.md) | Technical design: HLD/LLD, stack, modules, folder layout |
| 04 | [API Spec](04_API_Spec.md) | HTTP contract, JSON schemas, error codes |
| 05 | [CV/ML Spec](05_CV_ML_Spec.md) | YOLO training, datasets, mAP@0.5 + False Escape Rate |
| 06 | [RAG Design](06_RAG_Design.md) | Core RAG component (implemented in `pcb_rag_core/`) |
| 07 | [Test Plan](07_Test_Plan.md) | Test levels, cases mapped to FR IDs, acceptance gates |
| 08 | [Deployment & Ops](08_Deployment_Ops.md) | Runbook, env vars, latency budget, monitoring |
| 09 | [Roadmap & Risks](09_Roadmap_Risks.md) | Phases, risks, open questions |
| 10 | [SolderSight Reference](10_SolderSight_Reference.md) | Patterns adopted from Desktop\soldersight: template-diff crops, severity/disposition, fail-closed policy gate |
| 11 | [Factory Core](11_Factory_Core.md) | Board-level engine: spatial BOM, triage/NMS/rollup, SPC alerts, corrections ledger, eval harness (`feat/factory-intelligence-core`) |

**System in one line:** phone camera → YOLO + OCR → `DefectDetection` JSON → multi-facet RAG (BOM + IPC-A-610 + repair logs) → grounded `DiagnosisReport` JSON → report on phone.

```mermaid
flowchart LR
  A["1. Phone Capture<br/>live stream / photo"] -->|"Raw Frame"| B["2. Vision + OCR<br/>YOLO / RT-DETR + PaddleOCR"]
  B -->|"DefectDetection"| C["3. Core RAG Engine<br/>pcb_rag_core/"]
  C -->|"DiagnosisReport"| D["4. Report on Phone"]
  subgraph C
    R["ChromaDB retriever<br/>3 filtered lookups: BOM + IPC + Logs"] --> E["Grounded LLM synthesis<br/>+ citations"]
  end
```

**Status:** Core RAG component implemented & verified offline (`pcb_rag_core/run_test.py`, mock LLM when `GEMINI_API_KEY` unset). CV/phone/FastAPI layers are specified here, not yet implemented — they plug into the same JSON contract.

**Traceability:** PRD goals → SRD FR/NFR IDs → TRD modules → API endpoints → Test cases. Every FR ID appears in at least one test case (07) and one module (03).
