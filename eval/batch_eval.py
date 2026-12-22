"""Batch comparison (roadmap item 5): full-frame vs quadrant-crop detection modes.

Scores the YOLO weights on local populated-board photos in two modes at IoU>=0.5:
  * full  — model.predict on the whole photo, every instance with tight boxes
  * crop  — our image_input quadrant pipeline (top-1 label per quadrant crop,
            tight box mapped back), i.e. exactly what the CLI quadrant path does
Reports per-class AP50 + P/R@0.25 for the focus classes (solder_bridge,
missing_component) and **per-image False Escape Rate**: a defective image
(GT focus instance present) with zero matched focus TPs at the operating
threshold counts as an escape — the board-level metric the factory cares about.
Usage:
  python eval/batch_eval.py --weights <best.pt> [--split test|all]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_eval import CLASSES, FOCUS, _iou, _load_gt  # noqa: E402

NAME_TO_ID = {v: k for k, v in CLASSES.items()}
OP_CONF = 0.25
PRED_FLOOR = 0.05


def _match_ranked(ranked, gt_lookup, total_gt):
    """Greedy IoU matching. ranked: [(conf, box, img_idx)] sorted desc by caller.
    Returns (tp_flags aligned with ranked, matched_state)."""
    matched = {idx: [False] * len(boxes) for idx, boxes in gt_lookup.items()}
    flags = []
    for _conf, box, idx in ranked:
        hit, best_j, best_iou = False, -1, 0.5
        for j, gbox in enumerate(gt_lookup.get(idx, [])):
            if matched[idx][j]:
                continue
            iou = _iou(box, gbox)
            if iou >= best_iou:
                best_iou, best_j, hit = iou, j, True
        if hit:
            matched[idx][best_j] = True
        flags.append(1 if hit else 0)
    return flags


def _ap50(flags, total_gt):
    if not total_gt:
        return None
    tp = fp = 0
    prev_rec, ap = 0.0, 0.0
    for t in flags:
        tp += t; fp += 1 - t
        rec = tp / total_gt
        ap += (rec - prev_rec) * (tp / max(1, tp + fp))
        prev_rec = rec
    return round(ap, 4)


def summarize(preds_by_image: dict[int, list[tuple]], gt_by_image: dict[int, dict]) -> dict:
    """preds_by_image: idx -> [(cid, conf, xyxy)]; gt_by_image: idx -> {cid: [xyxy]}.
    Returns per-focus-class metrics + focus FER (per-image escapes)."""
    focus_ids = [NAME_TO_ID[n] for n in FOCUS]
    out = {}
    focus_tp_images = set()
    defective_images = {idx for idx, gt in gt_by_image.items()
                        if any(gt.get(cid) for cid in focus_ids)}
    for cid in focus_ids:
        gt_lookup = {idx: gt.get(cid, []) for idx, gt in gt_by_image.items() if gt.get(cid)}
        total_gt = sum(len(b) for b in gt_lookup.values())
        ranked = sorted(
            [(conf, box, idx) for idx, preds in preds_by_image.items()
             for (pcid, conf, box) in preds if pcid == cid],
            key=lambda t: -t[0])
        flags = _match_ranked(ranked, gt_lookup, total_gt)
        tp_op = sum(1 for (conf, _, _), t in zip(ranked, flags) if conf >= OP_CONF and t)
        fp_op = sum(1 for (conf, _, _), t in zip(ranked, flags) if conf >= OP_CONF and not t)
        for (conf, _box, idx), t in zip(ranked, flags):
            if conf >= OP_CONF and t:
                focus_tp_images.add(idx)
        out[CLASSES[cid]] = {
            "gt": total_gt, "AP50": _ap50(flags, total_gt),
            "P@0.25": round(tp_op / (tp_op + fp_op), 4) if (tp_op + fp_op) else 0.0,
            "R@0.25": round(tp_op / total_gt, 4) if total_gt else None,
            "TP": tp_op, "FP": fp_op, "FN": total_gt - tp_op,
        }
    escapes = defective_images - focus_tp_images
    out["_fer_focus"] = {
        "defective_images": len(defective_images),
        "escapes": len(escapes),
        "FER": round(len(escapes) / len(defective_images), 4) if defective_images else None,
        "escape_images": sorted(escapes),
    }
    return out


def evaluate_batch(weights: str, root: Path, split: str | None) -> dict:
    from PIL import Image
    from ultralytics import YOLO
    sys.path.insert(0, str(ROOT / "pcb_rag_core"))
    from image_input import YoloCropClassifier, detections_from_image

    model = YOLO(weights)
    img_dir = root / "images" / split if split else root / "images"
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gt_by_image, full_preds, crop_preds = {}, {}, {}
    crop_clf = YoloCropClassifier(model=model, conf=PRED_FLOOR)
    for idx, img_path in enumerate(images):
        w, h = Image.open(img_path).size
        label_path = root / "labels" / img_path.relative_to(root / "images").with_suffix(".txt")
        gt_by_image[idx] = _load_gt(label_path, w, h)
        res = model.predict(str(img_path), conf=PRED_FLOOR, verbose=False)[0]
        full_preds[idx] = [(int(c), float(cf), [float(v) for v in b])
                            for c, cf, b in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]
        dets = detections_from_image(img_path.read_bytes(), "EVAL", classifier=crop_clf)
        crop_preds[idx] = [(NAME_TO_ID[d.cv_class], d.confidence, [float(v) for v in d.bbox])
                           for d in dets if d.cv_class in NAME_TO_ID]
    return {
        "weights": str(weights), "split": split, "images": len(images),
        "iou": 0.5, "operating_conf": OP_CONF,
        "full_frame": summarize(full_preds, gt_by_image),
        "quadrant_crop": summarize(crop_preds, gt_by_image),
        "image_names": [p.name for p in images],
    }


def format_markdown(r: dict) -> str:
    lines = [f"## Batch Mode Comparison ({r['split'] or 'all'} split, {r['images']} images)", "",
             "| Mode | Class | GT | AP50 | P@0.25 | R@0.25 | FER (focus, per-image) |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |"]
    for mode in ("full_frame", "quadrant_crop"):
        m = r[mode]
        fer = m["_fer_focus"]
        for name in FOCUS:
            v = m[name]
            lines.append(f"| {mode} | {name} | {v['gt']} | {v['AP50']} | {v['P@0.25']} | {v['R@0.25']} | "
                         f"{fer['FER']} ({fer['escapes']}/{fer['defective_images']}) |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "sample_images" / "solder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("batch_results.json"))
    args = ap.parse_args(argv)
    result = evaluate_batch(args.weights, args.root, None if args.split == "all" else args.split)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(format_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
