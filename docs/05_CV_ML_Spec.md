# 05 — CV/ML Specification (Vision Layer — future module, frozen contract)
Feeds FR-01..04. Model itself is **not** in this repo yet; this spec is the build/eval contract.

## 1. Task
Object detection on full-board frames: class ∈ {`solder_bridge`, `missing_component`, `hairline_scratch`} + bbox + confidence. Then OCR nearest silkscreen → `DefectDetection` (04).

## 2. Datasets (starter / public)
- **PKU-Market-PCB:** synthetic+real; missing hole, mouse bite, open circuit, short, spur, spurious copper — map pseudo-labels to our 3 classes, validate mapping manually.
- **DeepPCB:** 1,500 template/test image pairs — good for *missing component* via template diff baseline.
- **Own phone captures (required):** real lighting/glare/focus distribution of target shop; public sets alone will not transfer. Collect ≥300 boards/class ambition, annotate bbox tightly (bridge = pin-pair span, scratch = full gouge line, missing = pad footprint).

Split by **board serial/session, not random frame** (prevent leakage). Hold out test set untouched until final eval.

## 3. Models & training
Baseline: YOLO11 (or RT-DETR) fine-tune, input 1280+, mosaic off late epochs. Tiny-defect tactics: tiling/SAHI-style crops on 4K phone frames, copy-paste augmentation for bridges, glare simulation (bright specular blobs as negatives), class-weighted loss (scratches hardest). Export ONNX; server-side inference v1 (phone thin client).

## 4. Metrics (release gates)
- **mAP@0.5:** per class AP at IoU≥0.50, averaged over classes. Gate ≥0.80 overall; report per-class (scratch expected lowest).
- **False Escape Rate (FER)** = defective boards passed as OK / all defective boards. Gate <1%. Tune confidence threshold for **recall-first** operating point: target recall ≥0.99 on bridges/missing, accept more false alarms (human second look) over escapes.
- Also track: precision (false-alarm burden), latency/frame, per-lighting-condition breakdown (glare subset FER reported separately).
- Confusion audit: every test-set escape gets root-cause (too small? glare? label error?) before threshold changes.

## 5. Phone capture constraints (software must handle, ops must respect)
| Issue | Mitigation |
|---|---|
| Autofocus hunting on shiny boards | lock focus/exposure at fixed stand height; reject blurry frames (sharpness check → retake prompt) |
| Blur <8–10 cm, macro need | clip-on macro lens, or capture 4K + crop region of interest |
| Flash glare = fake bridges | flash OFF; diffuse lamp/ring light; glare-augmented training negatives |
| Motion on conveyor | short exposure, frame debounce in stream mode (04 §2) |

## 6. OCR (silkscreen)
PaddleOCR over frame; associate nearest OCR token to bbox (distance-weighted, must match `^[URC][0-9]+$` pattern). Unreadable ⇒ `nearest_silkscreen=null` (retriever then correctly returns no BOM hit — see 06).

## 7. Adapter interface (to build)
`detect(frame, board_id?) -> list[DefectDetection]` — the *only* function the app/CV work needs to deliver. Until it exists, `run_test.py` mocks it.
