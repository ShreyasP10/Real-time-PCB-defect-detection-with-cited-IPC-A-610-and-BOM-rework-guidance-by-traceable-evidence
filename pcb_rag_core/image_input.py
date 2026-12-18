"""Image-based input (Stage 02): photo bytes -> list[DefectDetection] -> board report.

Replaces hand-written JSON detections: a phone/board photo goes in, crops are
proposed (template-diff when a golden template exists, else quadrant grid),
each crop is labelled by a pluggable classifier, optional OCR tokens are
attached by nearest-token lookup, and results feed BoardInspector unchanged.

Classifier protocol: callable(crop_jpeg_bytes, Region) -> CropLabel.
  - label.defect_type=None means "not a defect we report" -> region skipped.
  - label.cv_class is the raw detector label; defect_type is resolved through
    CV_CLASS_TO_FAMILY, so DeepPCB/YOLO26 labels need no adapter changes here.
YoloCropClassifier wraps any Ultralytics YOLO weights (e.g. the researched
ParsaVictor solder model) lazily — ultralytics is NOT a core dependency.
"""
import io, logging, re, sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)
try:
    from schemas import CV_CLASS_TO_FAMILY, DefectDetection
    from vision_adapter import Region, align_to_template, changed_regions, crop_bytes, grid_regions
except ImportError:
    from .schemas import CV_CLASS_TO_FAMILY, DefectDetection
    from .vision_adapter import Region, align_to_template, changed_regions, crop_bytes, grid_regions

_DESIGNATOR_RE = re.compile(r"^[A-Z]{1,3}[0-9]+$")


@dataclass
class CropLabel:
    defect_type: str | None = None   # canonical family, or None = skip region
    cv_class: str | None = None      # raw detector label (preserved on the detection)
    confidence: float = 0.0
    severity: str | None = None


def _read_bytes(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    raise TypeError(f"image/template must be bytes or a file path, got {type(source).__name__}")


def nearest_designator(tokens, region: Region) -> str | None:
    """Nearest OCR token (text, bbox) matching a designator pattern to the region centre."""
    if not tokens:
        return None
    cx, cy = (region.x1 + region.x2) / 2, (region.y1 + region.y2) / 2
    best, best_d = None, float("inf")
    for text, bbox in tokens:
        t = str(text).upper().strip()
        if not _DESIGNATOR_RE.match(t):
            continue
        try:
            if len(bbox) < 4:
                continue
            d = abs((float(bbox[0]) + float(bbox[2])) / 2 - cx) + abs((float(bbox[1]) + float(bbox[3])) / 2 - cy)
        except (TypeError, ValueError, IndexError):
            continue  # malformed OCR token: skip it, never crash the whole image
        if d < best_d:
            best, best_d = t, d
    return best


def detections_from_image(image, board_id: str, *, template=None, classifier=None,
                          assumed_defect_type: str | None = None, assumed_confidence: float = 0.9,
                          assumed_severity: str | None = None, ocr=None,
                          frame_source: str = "image_input") -> list[DefectDetection]:
    """Photo (bytes or path) -> detections. Template-diff if template given, else quadrants.

    ocr: optional callable(image_bytes) -> [(text, bbox), ...]; nearest designator token
    to each region becomes nearest_silkscreen (BoardInspector's CPL mapper can refine it).
    """
    if assumed_defect_type is not None:
        # Fail fast on caller typo: silently yielding [] would read as a clean board.
        if CV_CLASS_TO_FAMILY.get(assumed_defect_type, assumed_defect_type) not in (
                "solder_bridge", "missing_component", "hairline_scratch"):
            raise ValueError(f"assumed_defect_type {assumed_defect_type!r} is not a known defect family/cv_class")
        if assumed_severity not in (None, "cosmetic", "minor", "major", "critical"):
            raise ValueError(f"assumed_severity {assumed_severity!r} invalid")
    img = _read_bytes(image)
    try:
        if template is not None:
            tpl = _read_bytes(template)
            aligned = align_to_template(img, tpl)
            regions = changed_regions(tpl, aligned)
            work = aligned
        else:
            regions, work = grid_regions(img, grid=2), img
    except FileNotFoundError:
        raise
    except Exception as e:  # PIL UnidentifiedImageError (a SyntaxError!) etc. -> clear contract error
        raise ValueError(f"could not read image/template (corrupt or unsupported format): {type(e).__name__}: {e}") from e
    tokens = None
    if ocr is not None:
        try:
            tokens = ocr(img)
        except Exception as e:  # OCR down must not lose the board: detections proceed unlabeled
            logger.warning("OCR failed (%s: %s); continuing without silkscreen labels", type(e).__name__, e)
    if classifier is None and assumed_defect_type is None:
        raise ValueError("detections_from_image needs a classifier= callable "
                         "(see YoloCropClassifier) or assumed_defect_type=")
    dets = []
    for region in regions:
        try:
            if classifier is not None:
                label = classifier(crop_bytes(work, region), region)
            else:
                label = CropLabel(defect_type=assumed_defect_type, cv_class=assumed_defect_type,
                                  confidence=assumed_confidence, severity=assumed_severity)
            if label.defect_type is None:
                continue
            family = CV_CLASS_TO_FAMILY.get(label.cv_class or label.defect_type, label.defect_type)
            if family not in ("solder_bridge", "missing_component", "hairline_scratch"):
                logger.warning("skipping region %s: no IPC family for label %r", region.bbox, label)
                continue  # raw label we have no IPC family for: skip, never guess (logged, not silent)
            dets.append(DefectDetection(
                board_id=board_id, defect_type=family, cv_class=label.cv_class,
                confidence=label.confidence, bbox=region.bbox, severity=label.severity,
                nearest_silkscreen=nearest_designator(tokens, region), frame_source=frame_source))
        except Exception as e:  # incl. pydantic ValidationError from a bad classifier label
            # Per-crop isolation (SolderSight pattern): one bad crop/classifier failure
            # must not lose the rest of the board — logged loudly, region skipped.
            logger.warning("crop classification failed for region %s (%s: %s); region skipped",
                           region.bbox, type(e).__name__, e)
            continue
    return dets


class YoloCropClassifier:
    """Crop classifier backed by Ultralytics YOLO weights (lazy import).

    model: pre-loaded YOLO object (for tests) or weights path/str for hf_hub_download
    output / local .pt. Returns the top detection per crop mapped via CV_CLASS_TO_FAMILY;
    classes outside the family map yield defect_type=None (region skipped).
    """

    def __init__(self, weights=None, model=None, conf: float = 0.25):
        self.conf = conf
        if model is not None:
            self.model = model
        elif weights:
            try:
                from ultralytics import YOLO
            except ImportError as e:
                raise ImportError("YoloCropClassifier needs ultralytics: pip install ultralytics") from e
            self.model = YOLO(str(weights))
        else:
            raise ValueError("YoloCropClassifier needs weights= or model=")

    def __call__(self, crop: bytes, region: Region) -> CropLabel:
        from PIL import Image
        results = self.model.predict(Image.open(io.BytesIO(crop)), conf=self.conf, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return CropLabel()
        def _list(v):
            return v.tolist() if hasattr(v, "tolist") else list(v)
        confs, classes = _list(boxes.conf), _list(boxes.cls)
        i = max(range(len(confs)), key=lambda k: confs[k])
        names = self.model.names  # dict[int,str] in ultralytics, list in some wrappers
        cls_id = int(classes[i])
        name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else (
            names[cls_id] if 0 <= cls_id < len(names) else str(cls_id))
        family = CV_CLASS_TO_FAMILY.get(name)
        return CropLabel(defect_type=family, cv_class=name, confidence=float(confs[i]))


def inspect_image(image, board_id: str, inspector, **kwargs):
    """Photo -> detections -> BoardDiagnosisReport (board_serial via kwargs pop)."""
    board_serial = kwargs.pop("board_serial", None)
    dets = detections_from_image(image, board_id, **kwargs)
    return inspector.inspect_board(board_id, dets, board_serial=board_serial)


def main(argv=None) -> int:
    import argparse, json
    from .indexer import PCBKnowledgeIndexer
    from .retriever import PCBContextRetriever
    from .engine import PCBRagEngine
    from .sample_kb import SAMPLE_DOCS
    from .triage import BoardInspector
    ap = argparse.ArgumentParser(description="Inspect a PCB photo: image -> detections -> board report JSON.")
    ap.add_argument("image", help="board photo (jpg/png)")
    ap.add_argument("--board-id", required=True)
    ap.add_argument("--template", default=None, help="golden known-good photo for template-diff")
    ap.add_argument("--assume-defect-type", default=None,
                    help="label every changed region as this family (demo when no classifier weights)")
    ap.add_argument("--weights", default=None, help="YOLO weights .pt used as crop classifier")
    ap.add_argument("--cpl", default=None, help="pick-and-place CSV for spatial designator mapping")
    ap.add_argument("--serial", default=None)
    args = ap.parse_args(argv)
    try:
        classifier = YoloCropClassifier(weights=args.weights) if args.weights else None
        idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
        eng = PCBRagEngine(PCBContextRetriever(idx.collection))
        mappers = {}
        if args.cpl:
            from .ingest import ingest_cpl_csv
            from .schemas import BoardGeometry, ComponentPlacement
            from .spatial_bom import SpatialBOMMapper
            from PIL import Image
            w, h = Image.open(args.image).size
            geom = BoardGeometry(board_id=args.board_id, image_width_px=w, image_height_px=h,
                                 board_width_mm=w / 12.8, board_height_mm=h / 12.8)  # ~80dpi placeholder scale
            mappers[args.board_id] = SpatialBOMMapper(
                geom, [ComponentPlacement(**p) for p in ingest_cpl_csv(args.cpl, args.board_id)])
        inspector = BoardInspector(eng, spatial_mappers=mappers)
        report = inspect_image(args.image, args.board_id, inspector, template=args.template,
                               classifier=classifier, assumed_defect_type=args.assume_defect_type,
                               board_serial=args.serial)
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as e:  # clean CLI errors, never a raw traceback for bad input
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
