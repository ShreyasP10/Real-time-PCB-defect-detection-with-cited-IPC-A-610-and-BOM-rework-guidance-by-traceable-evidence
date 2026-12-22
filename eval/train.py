"""Fine-tune YOLO11 on the solder-defect dataset (roadmap item 6).

Local dataset layout (sample_images/solder, see README) or any YOLO dataset:
  <root>/images/{train,val,test}/*.jpg   <root>/labels/{train,val,test}/*.txt
  <root>/data.yaml (generated if missing)

Smoke mode (this repo, CPU): 3 epochs on the 30-image local train subset proves
the pipeline — NOT a production model. Full training (GPU/Colab, ~1-2h):
  pip install ultralytics
  python eval/train.py --data-root sample_images/solder --epochs 100 --imgsz 800 --batch 16 --device 0
Larger corpus option: --download-unified fetches P-E-R-O/unified-pcb-defects-16c
(16-class unified set; set --classes from its data.yaml via --data-root to the
snapshot dir) — supported by pointing --data-root at the snapshot and letting
build_data_yaml find its data.yaml / images layout.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CLASS_NAMES = ["insufficient_solder", "excess_solder", "solder_bridge", "solder_void",
               "missing_component", "shifted_component", "burn", "physical_damage", "oxidation"]


def find_dataset(root: Path) -> tuple[Path, Path]:
    """Return (dataset_root, data_yaml). Uses existing data.yaml if present."""
    root = Path(root)
    existing = root / "data.yaml"
    if existing.exists():
        return root, existing
    # unified HF snapshot subdir fallback: first nested data.yaml with images/
    for cand in sorted(root.rglob("data.yaml")):
        return cand.parent, cand
    return root, build_data_yaml(root)


def build_data_yaml(root: Path) -> Path:
    """Generate data.yaml for <root>/images/{train,val,test} + labels/ layout."""
    root = Path(root)
    lines = [f"path: {root.resolve()}", "train: images/train", "val: images/val", "test: images/test",
             f"nc: {len(CLASS_NAMES)}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    out = root / "data.yaml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def count_split(root: Path, split: str) -> int:
    d = Path(root) / "images" / split
    return len([p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]) if d.exists() else 0


def train(weights_base: str, data_yaml: Path, *, epochs: int, imgsz: int, batch: int,
          device: str, out_dir: Path, name: str = "train") -> Path:
    from ultralytics import YOLO
    model = YOLO(weights_base)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                device=device, project=str(out_dir), name=name, exist_ok=True, verbose=False)
    best = Path(out_dir) / name / "weights" / "best.pt"
    if not best.exists():  # ultralytics may nest differently across versions
        found = sorted(Path(out_dir).rglob("best.pt"))
        if not found:
            raise RuntimeError(f"training finished but no best.pt under {out_dir}")
        best = found[0]
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=ROOT / "sample_images" / "solder")
    ap.add_argument("--download-unified", action="store_true",
                    help="download P-E-R-O/unified-pcb-defects-16c snapshot first (large)")
    ap.add_argument("--weights-base", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="finetune")
    ap.add_argument("--eval-after", action="store_true", help="score best.pt on the test split via detect_eval")
    args = ap.parse_args(argv)

    root = args.data_root
    if args.download_unified:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download("P-E-R-O/unified-pcb-defects-16c", repo_type="dataset"))
        print(f"unified dataset at: {root}")
    root, data_yaml = find_dataset(root)
    counts = {s: count_split(root, s) for s in ("train", "val", "test")}
    print(f"dataset: {root}\ndata.yaml: {data_yaml}\nimages per split: {counts}")
    if counts["train"] < 100:
        print("WARNING: tiny training set — smoke/pipeline run only, not a production model. "
              "Use the full corpus (download-unified or ParsaVictor zip) on GPU for real training.")
    out_dir = ROOT / "runs"
    best = train(args.weights_base, data_yaml, epochs=args.epochs, imgsz=args.imgsz,
                 batch=args.batch, device=args.device, out_dir=out_dir, name=args.name)
    print(f"best weights: {best}")
    if args.eval_after:
        from detect_eval import evaluate, format_markdown
        result = evaluate(str(best), root, "test")
        out = Path(__file__).with_name("train_eval_results.json")
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(format_markdown(result))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
