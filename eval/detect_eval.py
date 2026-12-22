"""Detector evaluation: YOLO weights vs YOLO-format ground truth on local photos.

Matches predictions to labels at IoU>=0.5 (greedy by confidence), reports per-class
precision/recall at an operating threshold plus all-point Average Precision (mAP@0.5).
Primary numbers should use the held-out split only (default: test/) — train/val images
may have been seen in training and inflate scores.
Usage:
  python eval/detect_eval.py --weights <best.pt> [--root sample_images/solder] [--split test]
Writes eval/detection_results.json and prints a Markdown summary.
"""
import argparse, json
from pathlib import Path

CLASSES = {0: "insufficient_solder", 1: "excess_solder", 2: "solder_bridge", 3: "solder_void",
           4: "missing_component", 5: "shifted_component", 6: "burn", 7: "physical_damage", 8: "oxidation"}
FOCUS = ("solder_bridge", "missing_component")
IOU_THRESHOLD = 0.5
PRED_CONF_FLOOR = 0.05   # collect low-conf preds for AP ranking; metrics use OP_CONF
OP_CONF = 0.25           # operating threshold (model card default)


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _load_gt(label_path: Path, w: int, h: int):
    boxes = {}  # class_id -> [xyxy...]
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        cid = int(float(p[0]))
        cx, cy, bw, bh = (float(v) for v in p[1:])
        boxes.setdefault(cid, []).append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                           (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def evaluate(weights: str, root: Path, split: str | None) -> dict:
    from ultralytics import YOLO
    model = YOLO(weights)
    img_dir = root / "images" / split if split else root / "images"
    if not img_dir.exists():
        img_dir = root / "images"
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    # per-class: gt boxes per image, preds (conf, xyxy, image_index)
    gt_by_class: dict[int, list[list]] = {}
    preds_by_class: dict[int, list[tuple]] = {}
    for idx, img_path in enumerate(images):
        from PIL import Image
        w, h = Image.open(img_path).size
        label_path = root / "labels" / img_path.relative_to(root / "images").with_suffix(".txt")
        gt = _load_gt(label_path, w, h)
        for cid, boxes in gt.items():
            gt_by_class.setdefault(cid, []).append((idx, boxes))
        res = model.predict(str(img_path), conf=PRED_CONF_FLOOR, verbose=False)[0]
        for cls_id, conf, xyxy in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
            preds_by_class.setdefault(int(cls_id), []).append((float(conf), [float(v) for v in xyxy], idx))

    per_class = {}
    for cid, cname in CLASSES.items():
        gt_images = gt_by_class.get(cid, [])
        total_gt = sum(len(b) for _, b in gt_images)
        gt_lookup = {idx: boxes for idx, boxes in gt_images}
        ranked = sorted(preds_by_class.get(cid, []), key=lambda t: -t[0])
        matched = {idx: [False] * len(boxes) for idx, boxes in gt_images}
        tp_flags = []
        for conf, box, idx in ranked:
            hit = False
            if idx in matched:
                best_iou, best_j = IOU_THRESHOLD, -1
                for j, gbox in enumerate(gt_lookup.get(idx, [])):
                    if matched[idx][j]:
                        continue
                    iou = _iou(box, gbox)
                    if iou >= best_iou:
                        best_iou, best_j, hit = iou, j, True
                if hit:
                    matched[idx][best_j] = True
            tp_flags.append(1 if hit else 0)
        # AP (all-point): area under precision-recall curve
        ap = 0.0
        if total_gt:
            tp_cum, fp_cum, prev_rec = 0, 0, 0.0
            for t in tp_flags:
                tp_cum += t; fp_cum += 1 - t
                rec = tp_cum / total_gt
                prec = tp_cum / max(1, tp_cum + fp_cum)
                ap += (rec - prev_rec) * prec
                prev_rec = rec
        # operating-point metrics at OP_CONF
        tp_op = sum(1 for (conf, _, _), t in zip(ranked, tp_flags) if conf >= OP_CONF and t)
        fp_op = sum(1 for (conf, _, _), t in zip(ranked, tp_flags) if conf >= OP_CONF and not t)
        fn_op = total_gt - tp_op
        per_class[cname] = {
            "gt_instances": total_gt,
            "predictions_at_floor": len(ranked),
            "AP50": round(ap, 4) if total_gt else None,
            f"P_at_{OP_CONF}": round(tp_op / (tp_op + fp_op), 4) if (tp_op + fp_op) else 0.0,
            f"R_at_{OP_CONF}": round(tp_op / total_gt, 4) if total_gt else None,
            "TP": tp_op, "FP": fp_op, "FN": fn_op,
        }
    aps = [v["AP50"] for v in per_class.values() if v["AP50"] is not None]
    return {
        "weights": str(weights), "root": str(root), "split": split,
        "images_evaluated": len(images),
        "iou_threshold": IOU_THRESHOLD, "operating_conf": OP_CONF,
        "mAP50_all_classes_with_gt": round(sum(aps) / len(aps), 4) if aps else None,
        "per_class": per_class,
    }


def format_markdown(r: dict) -> str:
    lines = [f"## Detector Evaluation — {r['split'] or 'all'} split ({r['images_evaluated']} images, IoU>={r['iou_threshold']})", "",
             "| Class | GT | AP50 | P@0.25 | R@0.25 | TP/FP/FN |", "| :--- | ---: | ---: | ---: | ---: | :---: |"]
    for name in FOCUS + tuple(c for c in CLASSES.values() if c not in FOCUS):
        v = r["per_class"][name]
        lines.append(f"| {name} | {v['gt_instances']} | {v['AP50']} | {v[f'P_at_{OP_CONF}']} | {v[f'R_at_{OP_CONF}']} | {v['TP']}/{v['FP']}/{v['FN']} |")
    lines.append(f"\n**mAP@0.5 (classes with GT): {r['mAP50_all_classes_with_gt']}**")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent / "sample_images" / "solder")
    ap.add_argument("--split", default="test", help="'test' (held-out, recommended), 'val', 'train', or 'all'")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("detection_results.json"))
    args = ap.parse_args(argv)
    result = evaluate(args.weights, args.root, None if args.split == "all" else args.split)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(format_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
