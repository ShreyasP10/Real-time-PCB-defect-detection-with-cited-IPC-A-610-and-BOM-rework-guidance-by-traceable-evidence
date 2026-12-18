# 10 — SolderSight Reference Notes

Reference inspected on this machine: `Desktop\soldersight` (`OneDrive\Desktop\soldersight\`) —
a mature PCB triage app + DeepPCB eval (FastAPI backend, React frontend, deterministic grader).
This doc records what was **adopted** into our core RAG component, and what was deliberately **not**.

## Adopted (with measured reason)

| SolderSight pattern | Evidence there | Adopted here |
|---|---|---|
| **Crops, not whole boards**: diff board vs known-good template on 8×8 grid (`backend/inspection.py`: `changed_regions`, `MIN_DELTA=5`, max 5 regions), upscale changed cells to 480px crops | Whole-board disposition accuracy 0.26–0.44 (7 frontier models, at/below constant baseline); board verdicts from crops 0.60–0.97 | `pcb_rag_core/vision_adapter.py`: `changed_regions()` + `grid_regions()` no-template fallback + `crop_bytes()` (same constants). Region proposals still need a classifier (YOLO/VLM) to assign `defect_type` → `detections_from_regions()` |
| **Severity + disposition contract**: every call returns `defect_type + severity{cosmetic,minor,major,critical} + disposition{pass,rework,scrap} + confidence + reason`, claimed board verdict inherits the *worst confident* region | Deterministic grader scores type+disposition vs labels; no LLM judge | `schemas.py`: optional `severity` on `DefectDetection`; `disposition` on `DiagnosisReport` derived from verdict (`VERDICT_TO_DISPOSITION`: REJECT→scrap, REWORK_REQUIRED→rework, ACCEPTABLE_WITH_MONITORING→pass) |
| **Fail-closed policy gate**: independent verifier checks "can ship" claim; no/invalid evidence ⇒ BLOCK/REVIEW, never ship; below `MIN_VERDICT_CONFIDENCE=0.5` a claim becomes a caveat, not a verdict | Gate blocked 14/14 self-contradicting boards (vision model wrote "visible short circuit" yet said ship); board with open+short falsely passed by classifier → violation 0.96 → blocked | `engine.py: apply_policy_gate()` — deterministic, runs on LLM *and* mock output, **both directions**: confidence <0.5 (incl. the [0.25,0.50) changed-crop band) ⇒ `HOLD_FOR_HUMAN_REVIEW`/`hold` whatever was proposed — a shaky claim can neither ship a bad board nor scrap a good one; `ACCEPTABLE_WITH_MONITORING` additionally requires an `ipc_rule` citation else `REWORK_REQUIRED`. `disposition` always re-derived from verdict. Directly targets False Escape Rate (04/05) |
| **DeepPCB I/O**: template/test pairs + annotation lines `x1 y1 x2 y2 code`, codes 1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pinhole | 30-pair subset committed in reference `data/deeppcb/`; drives its grader | `vision_adapter.py`: `parse_annotations()` + `detections_from_annotations()` — see Taxonomy decision below. All 6 codes kept; unknown code raises, never silently drops |
| **Corrections ledger**: inspector override appended as a row; enabled corrections become rules in next prompt; disabling is itself an append row | Measured lift on their boards: disposition 0%→83% after 3 corrections (same boards — loop demo, not held-out) | `repair_log` facet **plus** a dedicated `correction` facet (`retriever.py`, `doc_type="correction"`). Authority hierarchy enforced in `engine.py` SYSTEM_PROMPT + mock verdict path: **IPC-A-610 safety/clearance > Board BOM > Learned corrections > Historical logs** — a correction can refine, never weaken a Class 2/3 limit (tested with a rogue correction) |

## Taxonomy decision (Option B, two-stage)

Problem exposed by board `00041003`: template-diff found 5 real regions, 0 mapped under the
old short-only mapping. Two options were considered:

- **Option A (unified enum)** — rejected: merging bare-board and assembled-board classes into
  one enum collapses per-class mAP@0.5 (a `short` detector score must stay distinguishable
  from a `solder_bridge` score) and drags 6 bare-board classes into the product contract.
- **Option B (two-stage, adopted)** — `DefectDetection.cv_class` = raw detector label,
  preserved verbatim (`open|short|mousebite|spur|spurious_copper|pinhole` or YOLO labels);
  `DefectDetection.defect_type` = canonical IPC defect **family** (`schemas.py:CV_CLASS_TO_FAMILY`):
  unintended-conductor (`short`, `spur`, `spurious_copper`) → `solder_bridge` family;
  conductor damage (`open`, `mousebite`, `pinhole`) → `hairline_scratch` family.
  Retriever keys on the family, so an IPC rule is always found; mAP is reported per `cv_class`.

## Not adopted (out of scope for "core RAG first")

- **Mubit / Banyan Sapling hosted verifier** (`backend/verifier.py`, `sapling.py`): vendor research-preview service, currently paused with a fallback ladder there. Our gate is local/deterministic instead; a hosted verifier can later sit behind `apply_policy_gate`'s same contract.
- **Foundry (Evolve/Heal, A\* router + IPC-2221 DRC), glasses/worn surfaces, React frontend, HF Space, eval harness** (`eval/`, `u1-printsight/`): product/demo layers. Our Stage 01/02/04 (phone, YOLO+OCR, app UI) remain future work per 03/05 — they plug into `DefectDetection → DiagnosisReport` unchanged.
- **Their 6-type DeepPCB taxonomy as our primary contract**: our problem statement fixes 3 classes (bridge/missing/scratch). DeepPCB codes stay a *dataset-seeding* input via the mapping above, not a schema change.

## Known limitation: alignment (before phone input)

DeepPCB template/test pairs are pre-aligned; phone frames have perspective tilt and glare.
`changed_regions()` assumes alignment — before using it on phone frames, add a homography step
(ORB/SIFT feature match + RANSAC warp of the test frame onto the golden board), then diff.
Not yet implemented; tracked in 05 §5. YOLO-on-frame path does not need it.

## Net effect on architecture

Reference lesson, in one line: **never judge a whole board, never ship on an unverified claim.**
Our Stage 02 now has two proposal paths (YOLO boxes, or template-diff crops → classifier), and
Stage 03 cannot emit an "acceptable" verdict without confidence + a cited IPC rule — and holds
for a human on any low-confidence claim, in either direction.
