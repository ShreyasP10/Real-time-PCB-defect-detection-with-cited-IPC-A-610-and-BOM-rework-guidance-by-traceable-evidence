"""Spatial BOM mapper: bbox (px) -> board (mm) -> nearest CPL component.

Fallback/cross-check for OCR silkscreen: a defect near a placed component is
attributed to it geometrically when OCR missed the label. The max_radius cutoff
is load-bearing — a scratch in empty board space 20mm from any part must stay
unattributed rather than blame an unrelated resistor (see docs/06 hierarchy:
spatial attribution only feeds the retriever's designator, never overrides IPC).
"""
import math
try:
    from schemas import BoardGeometry, ComponentPlacement, DefectDetection, DesignatorSource
except ImportError:
    from .schemas import BoardGeometry, ComponentPlacement, DefectDetection, DesignatorSource


class SpatialBOMMapper:
    """Maps defect bboxes on an aligned board image to the nearest CPL component."""

    def __init__(self, geometry: BoardGeometry, placements: list[ComponentPlacement],
                 max_radius_mm: float = 6.0):
        self.geometry = geometry
        # Sorted so equidistant-placement ties resolve deterministically (designator, then x/y).
        self.placements = sorted(
            (p for p in placements if str(p.board_id).strip().upper() == str(geometry.board_id).strip().upper()),
            key=lambda p: (p.designator, p.x_mm, p.y_mm))
        if not math.isfinite(max_radius_mm) or max_radius_mm < 0:
            raise ValueError(f"max_radius_mm must be finite and >= 0, got {max_radius_mm}")
        self.max_radius_mm = max_radius_mm

    def bbox_to_mm(self, bbox: list[int]) -> tuple[float, float]:
        g = self.geometry
        x1, y1, x2, y2 = g.board_roi_px or [0, 0, g.image_width_px, g.image_height_px]
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        # Clamp into the board: a bbox centre outside the ROI is a capture/alignment
        # error and must not extrapolate to phantom off-board coordinates.
        u = min(1.0, max(0.0, (cx - x1) / max(1.0, (x2 - x1))))
        v = min(1.0, max(0.0, (cy - y1) / max(1.0, (y2 - y1))))
        x_mm = u * g.board_width_mm
        y_mm = (1.0 - v) * g.board_height_mm if g.origin == "bottom_left" else v * g.board_height_mm
        return round(x_mm, 2), round(y_mm, 2)

    def nearest_component(self, x_mm: float, y_mm: float, layer: str = "top"
                          ) -> tuple[ComponentPlacement | None, float | None]:
        if layer not in ("top", "bottom"):
            raise ValueError(f"layer must be 'top' or 'bottom', got {layer!r}")
        best, best_d = None, float("inf")
        for p in self.placements:
            if p.layer != layer:
                continue
            d = math.hypot(p.x_mm - x_mm, p.y_mm - y_mm)
            if d < best_d:
                best, best_d = p, d
        if best is None or best_d > self.max_radius_mm:
            return None, (round(best_d, 2) if best is not None else None)
        return best, round(best_d, 2)

    def enrich(self, det: DefectDetection, layer: str = "top"
               ) -> tuple[DefectDetection, DesignatorSource, tuple[float, float], float | None]:
        """Returns (detection with resolved designator, source, (x_mm, y_mm), dist_mm)."""
        xy = self.bbox_to_mm(det.bbox)
        cpl_hit, dist = self.nearest_component(*xy, layer=layer)
        ocr = (det.nearest_silkscreen or "").upper().strip() or None
        cpl = cpl_hit.designator if cpl_hit else None
        if ocr and cpl:
            source: DesignatorSource = "ocr_and_cpl" if ocr == cpl else "ocr_cpl_conflict"
            # On conflict, trust spatial CPL only when very close (<=2.5mm); else keep OCR & flag.
            chosen = cpl if (source == "ocr_cpl_conflict" and dist is not None and dist <= 2.5) else ocr
        elif ocr:
            source, chosen = "ocr", ocr
        elif cpl:
            source, chosen = "spatial_cpl", cpl
        else:
            source, chosen = "none", None
        return det.model_copy(update={"nearest_silkscreen": chosen}), source, xy, dist
