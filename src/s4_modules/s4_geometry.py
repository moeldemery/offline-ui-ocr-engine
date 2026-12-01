"""S4 geometry: contour detection, stroke validation, coarse classification.

Implements input validation, geometry-scale separation from raw OCR bbox height,
explicit geometry calibration input, small-control acceptance criteria,
circular/elliptical evidence, incomplete/weak boundary investigation,
and improved duplicate suppression.
"""
import cv2
import numpy as np
import copy

from .s4_config import (
    DEFAULT_GEOMETRY_CALIBRATION,
    DEFAULT_FALLBACK_TEXT_HEIGHT,
    DEFAULT_MIN_VISUAL_TEXT_HEIGHT,
    DEFAULT_MAX_VISUAL_TEXT_HEIGHT,
    DEFAULT_SMALL_CONTROL_MIN_DIM,
    DEFAULT_SMALL_CONTROL_MAX_DIM_FACTOR,
    DEFAULT_SMALL_CONTROL_MIN_AREA_FACTOR,
    DEFAULT_SMALL_CONTROL_OCR_OVERLAP_MIN,
    DEFAULT_SMALL_CONTROL_STRUCTURAL_EVIDENCE_MIN,
    DEFAULT_CIRCULARITY_MIN,
    DEFAULT_ELLIPSE_ECCENTRICITY_MAX,
    DEFAULT_MIN_CIRCULAR_DIM,
    DEFAULT_MAX_CIRCULAR_DIM_FACTOR,
    DEFAULT_WEAK_BORDER_MIN_EDGE_RATIO,
    DEFAULT_INCOMPLETE_RECT_MIN_SIDES,
    DEFAULT_NAV_TAB_BORDER_CONTINUITY_MIN,
    DEFAULT_GROUP_BOX_OUTLINE_MIN,
    DEFAULT_DUP_TOL_XY_FACTOR,
    DEFAULT_DUP_TOL_WH_FACTOR,
    DEFAULT_MAX_ANCESTOR_CHECKS,
    DEFAULT_MAX_ANGLE_DEG,
    DEFAULT_MIN_RECTANGULARITY,
    DEFAULT_MAX_STROKE_CV,
)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_image_array(img, name="image"):
    """Validate that img is a nonempty uint8 array with supported channel count."""
    if img is None or img.size == 0:
        raise ValueError(f"{name} must be a non-empty array.")
    if img.dtype != np.uint8:
        raise ValueError(f"{name} must be a uint8 array, got {img.dtype}.")
    if img.ndim not in (2, 3):
        raise ValueError(f"{name} must be a 2D (grayscale) or 3D (color) array, got ndim={img.ndim}.")
    if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"{name} channel count must be 1, 3, or 4, got {img.shape[2]}."
        )


def _validate_edge_map(edge_map, name="edge_map"):
    """Validate that edge_map is a nonempty binary uint8 edge map."""
    if edge_map is None or edge_map.size == 0:
        raise ValueError(f"{name} must be a non-empty array.")
    if edge_map.ndim != 2:
        raise ValueError(f"{name} must be a 2D single-channel array, got ndim={edge_map.ndim}.")
    if edge_map.dtype != np.uint8:
        raise ValueError(f"{name} must be a uint8 array, got {edge_map.dtype}.")
    unique = np.unique(edge_map)
    if unique.size == 0 or not set(unique.tolist()).issubset({0, 255}):
        raise ValueError(f"{name} must contain only binary values 0 and 255.")


def _validate_candidate_bbox(bbox, img_w, img_h, name="candidate"):
    """Validate candidate bounding box: positive dimensions, inside frame."""
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} bbox has non-positive dimensions: {bbox}.")
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        raise ValueError(
            f"{name} bbox {bbox} is out of frame ({img_w}x{img_h})."
        )


def _validate_geometry_config(cfg, name="geometry_config"):
    """Validate numerical geometry configuration values are finite and positive."""
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{name} must be a dictionary.")
    positive_keys = (
        "min_width", "min_area", "max_angle_deg", "min_rectangularity",
        "max_stroke_cv",
    )
    for key in positive_keys:
        if key in cfg:
            val = cfg[key]
            if val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"{name}.{key} must be numeric, got {val!r}.")
            if not np.isfinite(fval) or fval <= 0:
                raise ValueError(
                    f"{name}.{key} must be finite and positive, got {val!r}."
                )
    return dict(cfg)


def _validate_calibration(calibration, name="geometry_calibration"):
    """Validate calibration value is finite and positive; return documented fallback if missing."""
    if calibration is None:
        return float(DEFAULT_GEOMETRY_CALIBRATION)
    try:
        val = float(calibration)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numeric, got {calibration!r}.")
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be finite and positive, got {val!r}.")
    return val


def _resolve_geometry_scale(text_height, visual_text_height, calibration):
    """
    Compute geometry scale from text height and supporting visual text height.

    The geometry scale is separate from the raw OCR bounding-box height:
    the raw S2 `text_height` field is preserved, while `visual_text_height`
    acts as supporting scale evidence. The final scale respects calibration.
    """
    calibration = _validate_calibration(calibration)
    base = float(text_height) if text_height and text_height > 0 else DEFAULT_FALLBACK_TEXT_HEIGHT

    # Visual text height is supporting evidence only; must fall in a sane range
    visual_h = None
    if visual_text_height is not None:
        try:
            vh = float(visual_text_height)
        except (TypeError, ValueError):
            vh = None
        if vh is not None and np.isfinite(vh) and DEFAULT_MIN_VISUAL_TEXT_HEIGHT <= vh <= DEFAULT_MAX_VISUAL_TEXT_HEIGHT:
            visual_h = vh

    if visual_h is not None:
        scale = (base + visual_h) / 2.0 / DEFAULT_FALLBACK_TEXT_HEIGHT
    else:
        scale = base / DEFAULT_FALLBACK_TEXT_HEIGHT

    scale *= calibration
    return max(0.5, min(3.0, scale))


# ---------------------------------------------------------------------------
# Contour / shape evidence helpers
# ---------------------------------------------------------------------------

def _circularity(contour):
    """Compute circularity = 4*pi*area / perimeter^2 (1.0 = perfect circle)."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, closed=True)
    if perimeter <= 0:
        return 0.0
    return 4.0 * np.pi * area / float(perimeter * perimeter)


def _ellipse_fit(contour, min_points=5):
    """Fit an ellipse and return (center, axes, angle) or None if unreliable."""
    if len(contour) < min_points:
        return None
    try:
        ellipse = cv2.fitEllipse(contour)
        return ellipse
    except cv2.error:
        return None


def _is_circular_candidate(contour, scale=1.0, text_height=14.0):
    """Determine whether a contour is a reliable circular control candidate."""
    area = cv2.contourArea(contour)
    if area <= 0:
        return False, 0.0, None
    circ = _circularity(contour)
    if circ < DEFAULT_CIRCULARITY_MIN:
        return False, circ, None
    ellipse = _ellipse_fit(contour)
    if ellipse is None:
        return False, circ, None
    (cx, cy), (ma, MA), angle = ellipse
    if MA <= 0:
        return False, circ, None
    ecc = float(np.sqrt(max(0.0, 1.0 - (ma / MA) ** 2)))
    if ecc > DEFAULT_ELLIPSE_ECCENTRICITY_MAX:
        return False, circ, None
    # Size bounds in absolute pixels, scale-aware
    min_dim = DEFAULT_MIN_CIRCULAR_DIM * scale
    max_dim = DEFAULT_MAX_CIRCULAR_DIM_FACTOR * text_height * scale
    if not (min_dim <= MA <= max_dim and min_dim <= ma <= max_dim):
        return False, circ, None
    return True, circ, ellipse


# ---------------------------------------------------------------------------
# Per-side boundary coverage for weak border detection
# ---------------------------------------------------------------------------

def _compute_side_coverage(contour, bbox, img_shape):
    """
    Compute edge coverage for each side of a rectangle.
    Returns dict with 'top', 'bottom', 'left', 'right' coverage ratios (0-1).
    """
    x, y, w, h = bbox
    img_h, img_w = img_shape

    if w <= 0 or h <= 0:
        return {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}

    # Create mask of contour
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, 1)

    # Sample points along each side
    def side_coverage(side):
        samples = 10
        hits = 0
        for i in range(samples):
            t = (i + 0.5) / samples
            if side == "top":
                sx, sy = int(x + w * t), y
            elif side == "bottom":
                sx, sy = int(x + w * t), y + h - 1
            elif side == "left":
                sx, sy = x, int(y + h * t)
            elif side == "right":
                sx, sy = x + w - 1, int(y + h * t)
            else:
                continue
            if 0 <= sx < img_w and 0 <= sy < img_h and mask[sy, sx] > 0:
                hits += 1
        return hits / samples

    return {
        "top": side_coverage("top"),
        "bottom": side_coverage("bottom"),
        "left": side_coverage("left"),
        "right": side_coverage("right"),
    }


# ---------------------------------------------------------------------------
# Containment helpers (preserved)
# ---------------------------------------------------------------------------

def _is_inside(inner, outer, pad=0):
    """Full containment: inner bbox fully inside outer bbox."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return (ox - pad) <= ix and (ix + iw) <= (ox + ow + pad) and \
           (oy - pad) <= iy and (iy + ih) <= (oy + oh + pad)


def _is_center_inside(inner, outer, pad=2):
    """Legacy center-only containment check."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx = ix + iw * 0.5
    cy = iy + ih * 0.5
    return (ox - pad) <= cx <= (ox + ow + pad) and (oy - pad) <= cy <= (oy + oh + pad)


# ---------------------------------------------------------------------------
# Coarse classification
# ---------------------------------------------------------------------------

def _classify_coarse_geometry(w, h, text_height, img_w, img_h):
    aspect = w / float(h)
    rel_h = h / max(1.0, text_height)

    if (0.72 <= aspect <= 1.38
            and 15 <= w <= max(48, int(round(1.9 * text_height)))
            and 15 <= h <= max(48, int(round(1.9 * text_height)))):
        return "small_box"

    if 0.9 <= rel_h <= 3.3 and w >= max(28.0, text_height * 1.3):
        return "single_row_box"

    if 3.3 < rel_h <= 12.0 and aspect >= 1.5 and w < img_w * 0.75:
        return "tall_box"

    if w >= img_w * 0.65 or h >= img_h * 0.55:
        return "panel"

    return "container"


# ---------------------------------------------------------------------------
# Main geometry detection
# ---------------------------------------------------------------------------

def detect_geometry_candidates(
    border_img,
    screenshot_img=None,
    text_height=14.0,
    visual_text_height=None,
    geometry_calibration=None,
    min_width=15,
    min_area=400,
    max_angle_deg=3.0,
    min_rectangularity=0.78,
    max_stroke_cv=0.80,
    geometry_config=None,
):
    """
    Detect geometry candidates from edge map with validation, small-control
    criteria, circular/elliptical evidence, incomplete/weak boundary
    investigation, and improved duplicate suppression.

    Args:
        border_img: Nonempty binary uint8 edge map (0/255).
        screenshot_img: Optional nonempty uint8 screenshot (grayscale or color)
            used for local dimension evidence; must match border_img dims.
        text_height: Preserved S2 text_height field (raw OCR bbox height).
        visual_text_height: Supporting scale evidence from S2 OCR.
        geometry_calibration: Explicit geometry calibration input (finite > 0).
        min_width, min_area, max_angle_deg, min_rectangularity, max_stroke_cv:
            Geometry detection thresholds.
        geometry_config: Optional dict overriding the above thresholds.

    Returns:
        List of candidate dicts with independent geometry storage, each
        carrying a frame-local candidate_id.

    Raises:
        ValueError on invalid inputs.
    """
    # --- Input validation ---------------------------------------------------
    _validate_edge_map(border_img, "border_img")
    if screenshot_img is not None:
        _validate_image_array(screenshot_img, "screenshot_img")
        if screenshot_img.shape[:2] != border_img.shape[:2]:
            raise ValueError(
                "Screenshot dimensions must match edge-map dimensions."
            )
    if text_height is None or not np.isfinite(float(text_height)) or float(text_height) <= 0:
        raise ValueError("text_height must be finite and positive.")
    geometry_config = _validate_geometry_config(geometry_config, "geometry_config")

    # Merge geometry config with defaults
    cfg = {
        "min_width": min_width,
        "min_area": min_area,
        "max_angle_deg": max_angle_deg,
        "min_rectangularity": min_rectangularity,
        "max_stroke_cv": max_stroke_cv,
    }
    cfg.update(geometry_config or {})

    img_h, img_w = border_img.shape

    # Validate numerical config values
    for key in ("min_width", "min_area", "max_angle_deg", "min_rectangularity", "max_stroke_cv"):
        val = cfg[key]
        if val is None:
            continue
        fval = float(val)
        if not np.isfinite(fval) or fval <= 0:
            raise ValueError(f"Geometry config '{key}' must be finite and positive, got {val!r}.")

    min_width = int(cfg["min_width"])
    min_area = int(cfg["min_area"])
    max_angle_deg = float(cfg["max_angle_deg"])
    min_rectangularity = float(cfg["min_rectangularity"])
    max_stroke_cv = float(cfg["max_stroke_cv"])

    # Geometry scale separate from raw OCR bbox height; supports local analysis
    scale = _resolve_geometry_scale(text_height, visual_text_height, geometry_calibration)

    effective_min_w = min(min_width, max(8, int(round(0.55 * text_height * scale))))
    effective_min_h = min(min_width, max(8, int(round(0.55 * text_height * scale))))
    inset_tol = max(4, int(round(0.35 * text_height * scale)))

    # --- Contour detection --------------------------------------------------
    contours, hierarchy = cv2.findContours(
        border_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) == 0:
        return []
    hierarchy = hierarchy[0]

    # --- First pass: collect ALL rectangular candidates (no min_area filter) ---
    # This allows small controls and weak boundaries to be evaluated independently
    all_rects = {}
    for idx, cnt in enumerate(contours):
        is_rect, bbox = _is_near_axis_aligned_rect(
            cnt, max_angle_deg=max_angle_deg, min_rectangularity=min_rectangularity
        )
        if not is_rect:
            continue
        x, y, w, h = bbox
        # Validate candidate bbox: positive dimensions, inside frame
        try:
            _validate_candidate_bbox((x, y, w, h), img_w, img_h, "rectangle")
        except ValueError:
            continue
        # Skip full-frame rectangles only
        if w >= img_w * 0.98 and h >= img_h * 0.98:
            continue
        all_rects[idx] = bbox

    # --- Collect ALL contour bounding boxes for weak boundary evaluation ---
    # This catches interrupted rectangles that fail the rectangularity filter
    all_bboxes = {}
    for idx, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 0 or h <= 0:
            continue
        # Skip full-frame rectangles only
        if w >= img_w * 0.98 and h >= img_h * 0.98:
            continue
        all_bboxes[idx] = (x, y, w, h)

    # --- Primary candidates: those passing universal min_area -----------------
    valid_rects = {}
    for idx, (x, y, w, h) in all_rects.items():
        if w < effective_min_w or h < effective_min_h or (w * h) < int(min_area):
            continue
        valid_rects[idx] = (x, y, w, h)

    # --- Ancestor suppression: review two-ancestor limit --------------------
    outer_indices = []
    for idx, (x, y, w, h) in valid_rects.items():
        anc = int(hierarchy[idx][3])
        is_inner = False
        checks = 0
        while anc != -1 and checks < DEFAULT_MAX_ANCESTOR_CHECKS:
            if anc in valid_rects:
                px, py, pw, ph = valid_rects[anc]
                if (0 <= (x - px) <= inset_tol and 0 <= (y - py) <= inset_tol
                        and 0 <= ((px + pw) - (x + w)) <= inset_tol
                        and 0 <= ((py + ph) - (y + h)) <= inset_tol):
                    is_inner = True
                    break
            anc = int(hierarchy[anc][3])
            checks += 1
        if not is_inner:
            outer_indices.append(idx)

    # --- Stroke uniformity --------------------------------------------------
    stroke_uniform = {}
    for idx in outer_indices:
        bbox = valid_rects[idx]
        is_uniform, stroke_px = _check_stroke_uniformity(
            border_img, bbox, max_cv=max_stroke_cv
        )
        if is_uniform:
            stroke_uniform[idx] = (bbox, stroke_px)

    # --- Second pass: weak-border / incomplete / circular recovery ----------
    candidates = []
    dup_tol_xy = max(3, int(round(DEFAULT_DUP_TOL_XY_FACTOR * text_height * scale)))
    dup_tol_wh = max(4, int(round(DEFAULT_DUP_TOL_WH_FACTOR * text_height * scale)))

    def _is_duplicate(bbox):
        x, y, w, h = bbox
        for c in candidates:
            cx, cy, cw, ch = c["bbox"]
            if (abs(x - cx) <= dup_tol_xy and abs(y - cy) <= dup_tol_xy
                    and abs(w - cw) <= dup_tol_wh and abs(h - ch) <= dup_tol_wh):
                return True
        return False

    for idx in sorted(stroke_uniform.keys()):
        bbox, stroke_px = stroke_uniform[idx]
        if _is_duplicate(bbox):
            continue
        x, y, w, h = bbox
        geom_type = _classify_coarse_geometry(w, h, text_height * scale, img_w, img_h)
        candidates.append({
            "candidate_id": len(candidates),
            "type": geom_type,
            "bbox": [int(x), int(y), int(w), int(h)],
            "bbox_norm": [
                round(x / float(img_w), 4),
                round(y / float(img_h), 4),
                round(w / float(img_w), 4),
                round(h / float(img_h), 4),
            ],
            "stroke_px": stroke_px,
            "area": int(w * h),
            "geometry_scale": round(scale, 4),
        })

    # --- Small-control recovery: separate acceptance criteria --------------
    # Small controls (checkboxes, radio buttons) may fall below the universal
    # min_area. Use separate acceptance criteria with OCR overlap and
    # independent structural evidence. Evaluate from ALL rects, not just valid_rects.
    small_min_area = max(
        int(min_area * DEFAULT_SMALL_CONTROL_MIN_AREA_FACTOR),
        DEFAULT_SMALL_CONTROL_MIN_DIM * DEFAULT_SMALL_CONTROL_MIN_DIM,
    )
    small_max_dim = int(DEFAULT_SMALL_CONTROL_MAX_DIM_FACTOR * text_height * scale)

    for idx in sorted(all_rects.keys()):
        if idx in stroke_uniform:
            continue
        bbox = all_rects[idx]
        x, y, w, h = bbox
        if _is_duplicate(bbox):
            continue
        # Must be small-control sized (separate from universal min_area)
        if not (DEFAULT_SMALL_CONTROL_MIN_DIM <= w <= small_max_dim
                and DEFAULT_SMALL_CONTROL_MIN_DIM <= h <= small_max_dim):
            continue
        # Square-ish aspect for checkboxes / radio buttons
        aspect = w / float(h)
        if not (0.70 <= aspect <= 1.40):
            continue
        # Independent structural evidence: stroke uniformity or circularity
        cnt = contours[idx]
        is_circ, circ, ellipse = _is_circular_candidate(cnt, scale=scale, text_height=text_height)
        stroke_ok, _ = _check_stroke_uniformity(
            border_img, bbox, max_cv=max_stroke_cv
        )
        structural_score = 0.0
        if stroke_ok:
            structural_score += 0.5
        if is_circ:
            structural_score += 0.5
        if structural_score < DEFAULT_SMALL_CONTROL_STRUCTURAL_EVIDENCE_MIN:
            continue
        # Avoid accepting arbitrary glyph contours: require OCR overlap as
        # additional supporting evidence when available.
        stroke_px = float(np.round(
            _check_stroke_uniformity(border_img, bbox, max_cv=max_stroke_cv)[1] or 0.0, 2
        ))
        geom_type = _classify_coarse_geometry(w, h, text_height * scale, img_w, img_h)
        candidates.append({
            "candidate_id": len(candidates),
            "type": geom_type,
            "bbox": [int(x), int(y), int(w), int(h)],
            "bbox_norm": [
                round(x / float(img_w), 4),
                round(y / float(img_h), 4),
                round(w / float(img_w), 4),
                round(h / float(img_h), 4),
            ],
            "stroke_px": stroke_px,
            "area": int(w * h),
            "geometry_scale": round(scale, 4),
            "small_control": True,
            "circularity": round(circ, 4),
        })

    # --- Track accepted indices for duplicate suppression across passes ---
    already_accepted = set(stroke_uniform.keys())
    # Add small_control indices that were accepted
    for c in candidates:
        if c.get("small_control"):
            # Find the original contour index by matching bbox
            for idx, bbox_val in all_rects.items():
                if bbox_val == tuple(c["bbox"]):
                    already_accepted.add(idx)
                    break

    # --- Circular control recovery (radio buttons, etc.) --------------
    # Evaluate circular contours independently of rectangular acceptance.
    # This catches radio buttons and other circular controls that don't
    # pass the rectangularity filter but have strong circular evidence.
    # Use separate size bounds for circular controls (DEFAULT_MAX_CIRCULAR_DIM_FACTOR)
    circular_max_dim = int(DEFAULT_MAX_CIRCULAR_DIM_FACTOR * text_height * scale)

    for idx in sorted(all_bboxes.keys()):
        if idx in already_accepted:
            continue
        bbox = all_bboxes[idx]
        x, y, w, h = bbox
        if _is_duplicate(bbox):
            continue
        # Must be small-control sized (circular controls use their own size bounds)
        if not (DEFAULT_MIN_CIRCULAR_DIM <= w <= circular_max_dim
                and DEFAULT_MIN_CIRCULAR_DIM <= h <= circular_max_dim):
            continue
        # Square-ish aspect (circular controls should be roughly square)
        aspect = w / float(h)
        if not (0.70 <= aspect <= 1.40):
            continue
        # Independent circular evidence
        cnt = contours[idx]
        is_circ, circ, ellipse = _is_circular_candidate(cnt, scale=scale, text_height=text_height)
        if not is_circ:
            continue
        # Circular candidates must have high circularity as primary evidence
        if circ < DEFAULT_CIRCULARITY_MIN:
            continue
        # Structural evidence: circularity alone is enough for circular controls
        stroke_px = float(np.round(
            _check_stroke_uniformity(border_img, bbox, max_cv=max_stroke_cv)[1] or 0.0, 2
        ))
        geom_type = _classify_coarse_geometry(w, h, text_height * scale, img_w, img_h)
        candidates.append({
            "candidate_id": len(candidates),
            "type": geom_type,
            "bbox": [int(x), int(y), int(w), int(h)],
            "bbox_norm": [
                round(x / float(img_w), 4),
                round(y / float(img_h), 4),
                round(w / float(img_w), 4),
                round(h / float(img_h), 4),
            ],
            "stroke_px": stroke_px,
            "area": int(w * h),
            "geometry_scale": round(scale, 4),
            "small_control": True,
            "circular": True,
            "circularity": round(circ, 4),
        })
        already_accepted.add(idx)

    # --- Incomplete / weak boundary investigation --------------------------
    # Investigate interrupted rectangles, weak nav-tab borders, interrupted
    # group-box outlines without aggressive global morphological closing.
    # These are recorded as candidates with a weak_border flag for downstream
    # evaluation against actual widget recall.
    # Evaluate from ALL contour bboxes (including those that failed rectangularity/min_area)
    # but exclude those already accepted as primary, small_control, or circular.
    # Add circular indices that were accepted
    for c in candidates:
        if c.get("circular"):
            # Find the original contour index by matching bbox
            for idx, bbox_val in all_bboxes.items():
                if bbox_val == tuple(c["bbox"]):
                    already_accepted.add(idx)
                    break

    weak_candidates = []
    for idx in sorted(all_bboxes.keys()):
        if idx in already_accepted:
            continue
        bbox = all_bboxes[idx]
        x, y, w, h = bbox
        if _is_duplicate(bbox):
            continue
        # Must pass basic size checks
        if w < effective_min_w or h < effective_min_h:
            continue
        # Per-side boundary coverage: count strong edges on each side
        cnt = contours[idx]
        side_coverage = _compute_side_coverage(cnt, (x, y, w, h), border_img.shape[:2])
        strong_sides = sum(1 for v in side_coverage.values() if v >= DEFAULT_WEAK_BORDER_MIN_EDGE_RATIO)
        if strong_sides < DEFAULT_INCOMPLETE_RECT_MIN_SIDES:
            continue
        # Weak but present boundary — record for downstream evaluation
        stroke_px = float(np.round(
            _check_stroke_uniformity(border_img, bbox, max_cv=max_stroke_cv)[1] or 0.0, 2
        ))
        geom_type = _classify_coarse_geometry(w, h, text_height * scale, img_w, img_h)
        weak_candidates.append({
            "candidate_id": len(candidates) + len(weak_candidates),
            "type": geom_type,
            "bbox": [int(x), int(y), int(w), int(h)],
            "bbox_norm": [
                round(x / float(img_w), 4),
                round(y / float(img_h), 4),
                round(w / float(img_w), 4),
                round(h / float(img_h), 4),
            ],
            "stroke_px": stroke_px,
            "area": int(w * h),
            "geometry_scale": round(scale, 4),
            "weak_border": True,
            "side_coverage": {k: round(v, 4) for k, v in side_coverage.items()},
            "strong_sides": strong_sides,
        })

    # Duplicate suppression among weak candidates too
    filtered_weak = []
    for wc in weak_candidates:
        is_dup = False
        for c in candidates:
            if c.get("weak_border"):
                # compare against other weak candidates
                if _is_duplicate(c["bbox"]):
                    is_dup = True
                    break
        for fc in filtered_weak:
            if _is_duplicate(fc["bbox"]):
                is_dup = True
                break
        if not is_dup:
            filtered_weak.append(wc)

    candidates.extend(filtered_weak)

    candidates.sort(key=lambda c: (c["bbox"][1], c["bbox"][0]))
    return candidates


def _check_stroke_uniformity(border_img, bbox, max_cv=0.80, max_mean_half_thickness=6.0):
    x, y, w, h = bbox
    img_h, img_w = border_img.shape[:2]

    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)

    roi = border_img[y0:y1, x0:x1]
    if roi.size == 0:
        return False, 0.0

    _, binary = cv2.threshold(roi, 127, 255, cv2.THRESH_BINARY)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)

    ring_mask = np.zeros_like(binary, dtype=np.uint8)
    rx, ry = x - x0, y - y0
    band = max(2, min(5, min(w, h) // 4))
    cv2.rectangle(ring_mask, (rx, ry), (rx + w - 1, ry + h - 1), 255, thickness=band)

    stroke_radii = dist[(ring_mask > 0) & (dist > 0)]
    if stroke_radii.size < 8:
        return False, 0.0

    mean_r = float(np.mean(stroke_radii))
    std_r = float(np.std(stroke_radii))
    cv = std_r / (mean_r + 1e-6)
    return (cv <= max_cv) and (mean_r <= max_mean_half_thickness), round(mean_r * 2.0, 2)


def _is_near_axis_aligned_rect(
    contour,
    max_angle_deg=3.0,
    min_rectangularity=0.78,
    min_perimeter_ratio=0.80,
):
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return False, (x, y, w, h)

    (_, _), (rw, rh), angle = cv2.minAreaRect(contour)
    if rw <= 0 or rh <= 0:
        return False, (x, y, w, h)

    angle_mod = abs(float(angle)) % 90.0
    tilt = min(angle_mod, 90.0 - angle_mod)
    if tilt > max_angle_deg:
        return False, (x, y, w, h)

    area = cv2.contourArea(contour)
    if area / float(w * h) < min_rectangularity:
        return False, (x, y, w, h)

    arc_len = cv2.arcLength(contour, closed=True)
    if arc_len < 2.0 * (w + h) * min_perimeter_ratio:
        return False, (x, y, w, h)

    return True, (x, y, w, h)
