"""
S5 — UI State and Hierarchy Stabilization

Validates S4 elements, infers widget states, builds hierarchy, and preserves provenance.
"""

from pathlib import Path
import json
import re
import cv2
import numpy as np
from PIL import Image
from copy import deepcopy


_PLACEHOLDER_ONLY_RE = re.compile(r"^[\s_\-./:]+$")


# ---------------------------------------------------------------------------
# Configuration defaults (can be overridden from config.json)
# ---------------------------------------------------------------------------
DEFAULT_INK_THRESHOLD = 0.14
DEFAULT_INDETERMINATE_THRESHOLD = 0.08
DEFAULT_MIN_INSET_PX = 2
DEFAULT_INSET_RATIO = 0.20
DEFAULT_RADIO_DOT_MIN_SIZE = 3
DEFAULT_RADIO_DOT_MAX_SIZE = 12
DEFAULT_TAB_HORIZONTAL_GAP_FACTOR = 1.5
DEFAULT_TAB_VERTICAL_TOL_FACTOR = 0.6
DEFAULT_ENABLED_CONTRAST_FACTOR = 0.7
DEFAULT_HIERARCHY_OVERLAP_THRESHOLD = 0.5


def _validate_config(config: dict) -> dict:
    """Validate and extract S5 configuration."""
    # Support both 'ui_state' and legacy 's5_state' section names
    ui_config = config.get("ui_state", config.get("s5_state", {}))

    # Validate and convert types, reject boolean flags
    def _get_float(key, default):
        val = ui_config.get(key, default)
        if isinstance(val, bool):
            raise ValueError(f"Config '{key}' must be a number, not boolean")
        return float(val)

    def _get_int(key, default):
        val = ui_config.get(key, default)
        if isinstance(val, bool):
            raise ValueError(f"Config '{key}' must be an integer, not boolean")
        return int(val)

    def _get_bool(key, default):
        val = ui_config.get(key, default)
        if isinstance(val, str):
            return val.lower() == "true"
        return bool(val)

    return {
        "ink_threshold": _get_float("ink_threshold", DEFAULT_INK_THRESHOLD),
        "indeterminate_threshold": _get_float("indeterminate_threshold", DEFAULT_INDETERMINATE_THRESHOLD),
        "min_inset_px": _get_int("min_inset_px", DEFAULT_MIN_INSET_PX),
        "inset_ratio": _get_float("inset_ratio", DEFAULT_INSET_RATIO),
        "radio_dot_min_size": _get_int("radio_dot_min_size", DEFAULT_RADIO_DOT_MIN_SIZE),
        "radio_dot_max_size": _get_int("radio_dot_max_size", DEFAULT_RADIO_DOT_MAX_SIZE),
        "tab_horizontal_gap_factor": _get_float("tab_horizontal_gap_factor", DEFAULT_TAB_HORIZONTAL_GAP_FACTOR),
        "tab_vertical_tol_factor": _get_float("tab_vertical_tol_factor", DEFAULT_TAB_VERTICAL_TOL_FACTOR),
        "enabled_contrast_factor": _get_float("enabled_contrast_factor", DEFAULT_ENABLED_CONTRAST_FACTOR),
        "hierarchy_overlap_threshold": _get_float("hierarchy_overlap_threshold", DEFAULT_HIERARCHY_OVERLAP_THRESHOLD),
        "enable_speculative_sections": _get_bool("enable_speculative_sections", False),
    }


def _validate_image_input(bgr_or_gray_img: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Validate image input and return grayscale version."""
    if bgr_or_gray_img is None or bgr_or_gray_img.size == 0:
        raise ValueError("Expected a non-empty image array.")

    if not isinstance(bgr_or_gray_img, np.ndarray):
        raise ValueError("Input must be a NumPy array.")

    if bgr_or_gray_img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (grayscale) or 3D (BGR) array, got {bgr_or_gray_img.ndim}D.")

    if bgr_or_gray_img.dtype != np.uint8:
        raise ValueError(f"Expected uint8 dtype, got {bgr_or_gray_img.dtype}.")

    if bgr_or_gray_img.ndim == 3 and bgr_or_gray_img.shape[2] != 3:
        raise ValueError(f"Expected 3 channels (BGR), got {bgr_or_gray_img.shape[2]}.")

    gray = (
        cv2.cvtColor(bgr_or_gray_img, cv2.COLOR_BGR2GRAY)
        if bgr_or_gray_img.ndim == 3
        else bgr_or_gray_img
    )
    img_h, img_w = gray.shape[:2]

    if img_h <= 0 or img_w <= 0:
        raise ValueError("Image dimensions must be positive.")

    return img_h, img_w, gray


def _validate_elements(elements: list[dict], img_h: int, img_w: int) -> list[dict]:
    """Validate and deep-copy elements, returning a new list with validated geometry."""
    validated = []
    seen_ids = set()

    for idx, el in enumerate(elements):
        if not isinstance(el, dict):
            raise ValueError(f"Element {idx} must be a dictionary.")

        # Validate element_id
        elem_id = el.get("element_id", idx)
        if elem_id in seen_ids:
            raise ValueError(f"Duplicate element_id: {elem_id}")
        seen_ids.add(elem_id)

        # Deep copy to preserve original
        item = deepcopy(el)

        # Validate bbox
        bbox = item.get("bbox", [0, 0, 0, 0])
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError(f"Element {elem_id}: bbox must be [x, y, w, h].")

        x, y, w, h = [int(v) for v in bbox]
        if w <= 0 or h <= 0:
            raise ValueError(f"Element {elem_id}: bbox width/height must be positive.")
        if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            raise ValueError(f"Element {elem_id}: bbox out of frame bounds.")

        item["bbox"] = [x, y, w, h]
        item["element_id"] = elem_id

        # Ensure ocr_bbox is independent
        ocr_bbox = item.get("ocr_bbox")
        if ocr_bbox is not None:
            if not isinstance(ocr_bbox, (list, tuple)) or len(ocr_bbox) != 4:
                raise ValueError(f"Element {elem_id}: ocr_bbox must be [x, y, w, h].")
            item["ocr_bbox"] = [int(v) for v in ocr_bbox]
        else:
            item["ocr_bbox"] = [x, y, w, h]

        # Validate type
        elem_type = item.get("type", "unknown")
        if not isinstance(elem_type, str):
            raise ValueError(f"Element {elem_id}: type must be string.")
        item["type"] = elem_type

        # Preserve source, text, label, value
        for field in ("source", "text", "label", "value", "state", "checked", "confidence"):
            if field in item and item[field] is not None:
                if not isinstance(item[field], (str, int, float, bool, type(None))):
                    item[field] = str(item[field])

        # Ensure nullable fields
        for field in ("text", "label", "value", "state", "checked"):
            if field not in item:
                item[field] = None

        validated.append(item)

    return validated


def _validate_theme(detected_theme: str) -> str:
    """Validate theme hint."""
    if detected_theme not in ("light", "dark"):
        raise ValueError(f"detected_theme must be 'light' or 'dark', got '{detected_theme}'.")
    return detected_theme


def _validate_thresholds(ink_threshold: float, indeterminate_threshold: float):
    """Validate state thresholds."""
    if not (0.0 <= ink_threshold <= 1.0):
        raise ValueError("ink_threshold must be in range [0, 1].")
    if not (0.0 <= indeterminate_threshold <= 1.0):
        raise ValueError("indeterminate_threshold must be in range [0, 1].")


def _safe_crop(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Safely crop image region with bounds checking."""
    h, w = img.shape[:2]
    cx0 = max(0, min(w, int(x0)))
    cy0 = max(0, min(h, int(y0)))
    cx1 = max(cx0, min(w, int(x1)))
    cy1 = max(cy0, min(h, int(y1)))
    if cx1 <= cx0 or cy1 <= cy0:
        return np.empty((0, 0), dtype=img.dtype)
    return img[cy0:cy1, cx0:cx1]


def _compute_interior_stats(
    gray: np.ndarray,
    bbox: list[int],
    detected_theme: str,
    inset_ratio: float = 0.20,
    min_inset_px: int = 2,
) -> tuple[float, float, np.ndarray]:
    """Compute interior luma, ink ratio, and normalized interior image."""
    x, y, w, h = [int(v) for v in bbox]
    inset_x = max(min_inset_px, int(round(w * inset_ratio)))
    inset_y = max(min_inset_px, int(round(h * inset_ratio)))

    if w - 2 * inset_x < 2:
        inset_x = max(1, w // 5)
    if h - 2 * inset_y < 2:
        inset_y = max(1, h // 5)

    core = _safe_crop(gray, x + inset_x, y + inset_y, x + w - inset_x, y + h - inset_y)
    if core.size == 0:
        return 128.0, 0.0, np.empty((0, 0), dtype=np.uint8)

    median_luma = float(np.median(core))
    norm = cv2.bitwise_not(core) if detected_theme == "light" else core

    bg_level = float(np.percentile(norm, 25 if detected_theme == "light" else 75))
    diff = cv2.absdiff(norm, np.full_like(norm, int(np.clip(bg_level, 0, 255))))
    _, fg = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

    ink_ratio = float(np.count_nonzero(fg)) / float(fg.size) if fg.size > 0 else 0.0
    return round(median_luma, 2), round(ink_ratio, 4), core


def _infer_checkbox_state(
    gray: np.ndarray,
    bbox: list[int],
    detected_theme: str,
    ink_threshold: float,
    indeterminate_threshold: float,
    inset_ratio: float,
    min_inset_px: int,
) -> tuple[str, bool | None, float]:
    """Infer checkbox state: checked, unchecked, indeterminate, or unknown."""
    _, ink_ratio, core = _compute_interior_stats(
        gray, bbox, detected_theme, inset_ratio, min_inset_px
    )

    if core.size == 0:
        return "unknown", None, ink_ratio

    # Try to find connected components for mark geometry
    norm = cv2.bitwise_not(core) if detected_theme == "light" else core
    _, fg = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    mark_found = False
    mark_area = 0
    mark_aspect_ratio = 0.0

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        cx = stats[label_id, cv2.CC_STAT_LEFT] + stats[label_id, cv2.CC_STAT_WIDTH] * 0.5
        cy = stats[label_id, cv2.CC_STAT_TOP] + stats[label_id, cv2.CC_STAT_HEIGHT] * 0.5
        cw = stats[label_id, cv2.CC_STAT_WIDTH]
        ch = stats[label_id, cv2.CC_STAT_HEIGHT]
        # Mark should be reasonably central and not too large
        if 0.2 <= cx / core.shape[1] <= 0.8 and 0.2 <= cy / core.shape[0] <= 0.8:
            if area < core.size * 0.5:
                mark_found = True
                mark_area = max(mark_area, area)
                mark_aspect_ratio = max(mark_aspect_ratio, cw / ch if ch > 0 else 0)

    # Analyze mark geometry for indeterminate (horizontal line)
    is_horizontal_mark = mark_found and mark_aspect_ratio > 2.0

    if ink_ratio >= ink_threshold and mark_found and not is_horizontal_mark:
        return "checked", True, ink_ratio
    elif ink_ratio >= indeterminate_threshold and mark_found and is_horizontal_mark:
        # Horizontal line mark -> indeterminate
        return "indeterminate", None, ink_ratio
    elif mark_found and is_horizontal_mark:
        return "indeterminate", None, ink_ratio
    elif ink_ratio >= ink_threshold and mark_found:
        return "checked", True, ink_ratio
    elif ink_ratio >= ink_threshold:
        return "checked", True, ink_ratio
    else:
        return "unchecked", False, ink_ratio


def _infer_radio_state(
    gray: np.ndarray,
    bbox: list[int],
    detected_theme: str,
    inset_ratio: float,
    min_inset_px: int,
    radio_dot_min_size: int,
    radio_dot_max_size: int,
) -> tuple[str, bool | None, float]:
    """Infer radio button state: selected, unselected, or unknown."""
    _, ink_ratio, core = _compute_interior_stats(
        gray, bbox, detected_theme, inset_ratio, min_inset_px
    )

    if core.size == 0:
        return "unknown", None, ink_ratio

    # Look for central dot
    norm = cv2.bitwise_not(core) if detected_theme == "light" else core
    _, fg = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    selected_dot_found = False

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        cw = stats[label_id, cv2.CC_STAT_WIDTH]
        ch = stats[label_id, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[label_id]

        # Check if dot is central and appropriately sized
        rel_cx = cx / core.shape[1]
        rel_cy = cy / core.shape[0]

        if (0.3 <= rel_cx <= 0.7 and 0.3 <= rel_cy <= 0.7 and
            radio_dot_min_size <= cw <= radio_dot_max_size and
            radio_dot_min_size <= ch <= radio_dot_max_size and
            area < core.size * 0.3):
            selected_dot_found = True
            break

    if selected_dot_found:
        return "selected", True, ink_ratio
    elif ink_ratio >= 0.05:  # Some ink but no clear dot
        return "unselected", False, ink_ratio
    else:
        return "unselected", False, ink_ratio


def _infer_text_input_state(text: str | None, gray: np.ndarray, bbox: list[int], detected_theme: str, inset_ratio: float, min_inset_px: int) -> tuple[str, str | None, str | None]:
    """Infer text input state: filled, empty, placeholder, or unknown.

    Returns: (state, value, value_status)
    value_status: "verified" | "unreadable" | "unknown"
    """
    raw = (text or "").strip()

    if not raw:
        # No OCR text - check visually if field appears empty
        x, y, w, h = [int(v) for v in bbox]
        inset_x = max(2, int(round(w * inset_ratio)))
        inset_y = max(2, int(round(h * inset_ratio)))

        if w - 2 * inset_x >= 2 and h - 2 * inset_y >= 2:
            core = gray[y + inset_y:y + h - inset_y, x + inset_x:x + w - inset_x]
            if core.size > 0:
                norm = cv2.bitwise_not(core) if detected_theme == "light" else core
                _, fg = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                ink_ratio = float(np.count_nonzero(fg)) / float(fg.size) if fg.size > 0 else 0.0
                if ink_ratio < 0.02:
                    return "empty", "", "verified"

        # Can't determine visually
        return "unknown", None, "unknown"

    # Has OCR text - check if it's placeholder-like
    if _PLACEHOLDER_ONLY_RE.match(raw):
        return "placeholder", raw, "verified"

    # Valid content (including numeric zero, single char, punctuation)
    return "filled", raw, "verified"


def _infer_dropdown_state(
    gray: np.ndarray,
    bbox: list[int],
    text: str | None,
    detected_theme: str,
    inset_ratio: float,
    min_inset_px: int,
) -> tuple[str, str | None, float, str | None]:
    """Infer dropdown state: selected, unselected, unknown.

    Returns: (state, value, ink_ratio, value_status)
    """
    x, y, w, h = [int(v) for v in bbox]
    raw = (text or "").strip()

    if raw and not _PLACEHOLDER_ONLY_RE.match(raw):
        return "selected", raw, 1.0, "verified"

    # Check left portion for selected content (exclude chevron region on right)
    chevron_w = max(8, int(round(w * 0.15)))  # Reserve right 15% for chevron
    left_w = max(4, w - chevron_w)
    pad = max(2, int(round(h * 0.15)))
    left_core = _safe_crop(gray, x + pad, y + pad, x + left_w, y + h - pad)

    ink_ratio = 0.0
    if left_core.size > 0:
        norm = cv2.bitwise_not(left_core) if detected_theme == "light" else left_core
        bg_level = float(np.percentile(norm, 20))
        diff = cv2.absdiff(norm, np.full_like(norm, int(np.clip(bg_level, 0, 255))))
        _, fg = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)
        ink_ratio = float(np.count_nonzero(fg)) / float(fg.size) if fg.size > 0 else 0.0

        if ink_ratio > 0.15:
            return "selected", raw, ink_ratio, "visual"

    # Check for short values in wide dropdowns
    if raw and (len(raw) <= 3 or (w / max(h, 1)) > 3.0):
        # Short value in wide dropdown - could be selected
        return "selected", raw, ink_ratio, "short_value"

    return "unselected", "", ink_ratio, "visual"


def _infer_tab_state(
    gray: np.ndarray,
    bbox: list[int],
    detected_theme: str,
    tab_entries: list[tuple[int, dict, float]],
    row: list[tuple[int, dict, float]],
    idx_in_row: int,
    tab_horizontal_gap_factor: float,
    tab_vertical_tol_factor: float,
) -> tuple[str, str | None]:
    """Infer tab state: active, inactive, or unknown."""
    # Check horizontal adjacency in row
    if len(row) <= 1:
        # Single tab - insufficient evidence for active state
        return "unknown", None

    # Check for selection indicators
    x, y, w, h = [int(v) for v in bbox]

    # Check border continuity (top border should be continuous for active tab)
    top_border = _safe_crop(gray, x, y, x + w, y + 3)
    if top_border.size > 0:
        norm = cv2.bitwise_not(top_border) if detected_theme == "light" else top_border
        _, fg = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        top_ink = float(np.count_nonzero(fg)) / float(fg.size) if fg.size > 0 else 0.0
        if top_ink > 0.3:
            return "active", None

    # Check local contrast against neighbors using consistent units [0, 1]
    if idx_in_row > 0:
        left_bbox = row[idx_in_row - 1][1]["bbox"]
        _, left_ink, _ = _compute_interior_stats(gray, left_bbox, detected_theme, 0.15, 2)
        _, curr_ink, _ = _compute_interior_stats(gray, bbox, detected_theme, 0.15, 2)
        # FIXED: Use ratio comparison instead of adding 10 to [0,1] values
        if curr_ink > left_ink * 1.3:
            return "active", None

    if idx_in_row < len(row) - 1:
        right_bbox = row[idx_in_row + 1][1]["bbox"]
        _, right_ink, _ = _compute_interior_stats(gray, right_bbox, detected_theme, 0.15, 2)
        _, curr_ink, _ = _compute_interior_stats(gray, bbox, detected_theme, 0.15, 2)
        if curr_ink > right_ink * 1.3:
            return "active", None

    return "inactive", None


def _infer_button_enabled_state(
    gray: np.ndarray,
    bbox: list[int],
    detected_theme: str,
    all_elements: list[dict],
    enabled_contrast_factor: float,
) -> tuple[str, str | None]:
    """Infer button enabled/disabled state."""
    _, ink_ratio, core = _compute_interior_stats(gray, bbox, detected_theme, 0.20, 2)

    if core.size == 0:
        return "unknown", None

    # Compare with neighboring buttons on same row
    x, y, w, h = [int(v) for v in bbox]
    cy = y + h * 0.5

    neighbor_inks = []
    for el in all_elements:
        if el is None or el.get("type") != "button":
            continue
        ex, ey, ew, eh = [int(v) for v in el["bbox"]]
        if abs((ey + eh * 0.5) - cy) <= h * 1.5 and abs(ex - x) <= w * 5:
            if el["bbox"] != bbox:
                _, n_ink, _ = _compute_interior_stats(gray, el["bbox"], detected_theme, 0.20, 2)
                neighbor_inks.append(n_ink)

    if not neighbor_inks:
        return "unknown", None

    median_neighbor = float(np.median(neighbor_inks))
    if ink_ratio < median_neighbor * enabled_contrast_factor:
        return "disabled", None
    elif ink_ratio > median_neighbor * 1.2:
        return "enabled", None
    else:
        return "unknown", None


def _infer_label_state(text: str | None) -> tuple[str, str | None]:
    """Infer label state."""
    raw = (text or "").strip()
    if not raw:
        return "empty", ""
    return "display", raw


def _is_rect_fully_inside(inner: list[int], outer: list[int], pad: int = 0) -> bool:
    """Check if inner rect is fully contained within outer rect."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return (ox - pad) <= ix and (ix + iw) <= (ox + ow + pad) and \
           (oy - pad) <= iy and (iy + ih) <= (oy + oh + pad)


def _build_hierarchy(elements: list[dict], overlap_threshold: float = 0.5) -> dict:
    """
    Build parent-child hierarchy from elements.

    Returns:
        dict with 'parent_id', 'children_ids' for each element,
        and 'root_ids' list
    """
    # Create mapping from element_id to index
    id_to_idx = {el["element_id"]: i for i, el in enumerate(elements)}

    # Initialize relationships
    parent_of = {}
    children_of = {el["element_id"]: [] for el in elements}

    # Find container elements
    containers = [el for el in elements if el.get("type") in ("group_box", "panel")]
    non_containers = [el for el in elements if el.get("type") not in ("group_box", "panel")]

    # For each non-container, find smallest valid parent
    for el in non_containers:
        bbox = el["bbox"]
        candidates = []

        for container in containers:
            if _is_rect_fully_inside(bbox, container["bbox"], pad=1):
                # Check meaningful overlap
                cx1, cy1 = bbox[0] + bbox[2] * 0.5, bbox[1] + bbox[3] * 0.5
                cx2, cy2 = container["bbox"][0] + container["bbox"][2] * 0.5, \
                          container["bbox"][1] + container["bbox"][3] * 0.5
                # Container must be significantly larger
                c_area = container["bbox"][2] * container["bbox"][3]
                e_area = bbox[2] * bbox[3]
                if c_area >= e_area * 1.2:
                    candidates.append((c_area, container["element_id"]))

        if candidates:
            # Select smallest valid container
            candidates.sort(key=lambda x: x[0])
            parent_id = candidates[0][1]
            parent_of[el["element_id"]] = parent_id
            children_of[parent_id].append(el["element_id"])

    # Build final structure
    result = {
        "parent_id": {},
        "children_ids": children_of,
        "root_ids": [],
    }

    for el in elements:
        elem_id = el["element_id"]
        if elem_id in parent_of:
            result["parent_id"][elem_id] = parent_of[elem_id]
        else:
            result["root_ids"].append(elem_id)

    # Validate no cycles and reciprocal relationships
    visited = set()
    rec_stack = set()

    def has_cycle(node_id):
        visited.add(node_id)
        rec_stack.add(node_id)
        for child_id in children_of.get(node_id, []):
            if child_id not in visited:
                if has_cycle(child_id):
                    return True
            elif child_id in rec_stack:
                return True
        rec_stack.remove(node_id)
        return False

    for elem_id in children_of:
        if elem_id not in visited:
            if has_cycle(elem_id):
                # Break cycle by removing the back-edge
                for child_id in list(children_of.get(elem_id, [])):
                    if child_id in rec_stack or child_id == elem_id:
                        children_of[elem_id].remove(child_id)

    # Validate reciprocal relationships
    for elem_id, parent_id in parent_of.items():
        if elem_id not in children_of.get(parent_id, []):
            children_of[parent_id].append(elem_id)

    for parent_id, child_ids in children_of.items():
        for child_id in child_ids:
            if parent_of.get(child_id) != parent_id:
                # Fix inconsistent relationship
                parent_of[child_id] = parent_id

    # Build final structure
    result = {
        "parent_id": parent_of,
        "children_ids": children_of,
        "root_ids": [],
    }

    for el in elements:
        elem_id = el["element_id"]
        if elem_id in parent_of:
            result["parent_id"][elem_id] = parent_of[elem_id]
        else:
            result["root_ids"].append(elem_id)

    return result


def infer_ui_states(
    bgr_or_gray_img: np.ndarray,
    elements: list[dict],
    detected_theme: str = "light",
    toggle_ink_threshold: float = 0.14,
    config: dict = None,
) -> dict:
    """
    S5 UI State and Hierarchy Stage.

    Args:
        bgr_or_gray_img: Screenshot image (BGR uint8 or grayscale)
        elements: List of S4 element dicts with bbox, type, text, label, etc.
        detected_theme: "light" or "dark"
        toggle_ink_threshold: Ink ratio threshold for checked state (legacy)
        config: Optional S5 configuration dict

    Returns:
        Dict with updated elements, hierarchy, and diagnostics
    """
    # Merge config
    if config is None:
        config = {}
    s5_config = _validate_config(config)

    # Validate inputs
    img_h, img_w, gray = _validate_image_input(bgr_or_gray_img)
    detected_theme = _validate_theme(detected_theme)
    _validate_thresholds(s5_config["ink_threshold"], s5_config.get("indeterminate_threshold", 0.08))

    elements = _validate_elements(elements, img_h, img_w)

    updated = []
    for el in elements:
        item = dict(el)  # Shallow copy (already deep copied in validation)
        elem_type = item.get("type", "unknown")
        bbox = item["bbox"]
        text = item.get("text", "")

        state = "unknown"
        value: str | None = text if text else None
        checked: bool | None = None
        enabled: str | None = None
        selected: str | None = None
        active: str | None = None
        state_metrics: dict = {}
        state_evidence: dict = {}
        value_status: str | None = None

        # State inference based on widget type
        if elem_type in ("checkbox", "radio"):
            if elem_type == "checkbox":
                state, checked, ink_ratio = _infer_checkbox_state(
                    gray, bbox, detected_theme,
                    s5_config["ink_threshold"],
                    s5_config.get("indeterminate_threshold", 0.08),
                    s5_config["inset_ratio"],
                    s5_config["min_inset_px"],
                )
                state_metrics["ink_ratio"] = ink_ratio
                state_evidence["ink_ratio"] = ink_ratio
            else:  # radio
                state, checked, ink_ratio = _infer_radio_state(
                    gray, bbox, detected_theme,
                    s5_config["inset_ratio"],
                    s5_config["min_inset_px"],
                    s5_config["radio_dot_min_size"],
                    s5_config["radio_dot_max_size"],
                )
                state_metrics["ink_ratio"] = ink_ratio
                state_evidence["ink_ratio"] = ink_ratio

            value = None
            state_metrics["checked"] = checked

        elif elem_type in ("text_input", "date_input"):
            state, cleaned_val, value_status = _infer_text_input_state(
                text, gray, bbox, detected_theme,
                s5_config["inset_ratio"], s5_config["min_inset_px"]
            )
            value = cleaned_val

        elif elem_type == "dropdown":
            state, selected_val, ink_ratio, value_status = _infer_dropdown_state(
                gray, bbox, text, detected_theme,
                s5_config["inset_ratio"],
                s5_config["min_inset_px"],
            )
            value = selected_val
            state_metrics["ink_ratio"] = ink_ratio
            state_evidence["ink_ratio"] = ink_ratio
            state_metrics["selected"] = (state == "selected")

        elif elem_type == "tab":
            # Tab state will be inferred after grouping
            state = "unknown"
            value = (text or "").strip() or None
            value_status = "unknown"

        elif elem_type == "button":
            state = "unknown"  # Will be determined after enabled analysis
            value = (text or "").strip() or None
            value_status = "unknown"

        elif elem_type == "label":
            state, value = _infer_label_state(text)
            value_status = "verified" if value else "empty"

        elif elem_type in ("group_box", "panel"):
            state = "container"
            value = (text or "").strip() or None
            value_status = "verified"

        else:
            state = "unknown"
            value = (text or "").strip() or None
            value_status = "unknown"

        # Store base state (will refine tabs/buttons later)
        item = dict(el)
        item["state"] = state
        item["value"] = value
        item["value_status"] = value_status
        item["checked"] = checked if elem_type in ("checkbox", "radio") else None
        item["enabled"] = None
        item["selected"] = None
        item["active"] = None
        if state_metrics:
            item["state_metrics"] = state_metrics
        if state_evidence:
            item["state_evidence"] = state_evidence

        updated.append(item)

    # --- Second pass: tab and button enabled state ---

    # Group tabs by rows
    tab_entries = []
    for idx, el in enumerate(updated):
        if el.get("type") == "tab":
            luma, _, _ = _compute_interior_stats(gray, el["bbox"], detected_theme, 0.25, 3)
            tab_entries.append((idx, el, luma))

    rows = []
    for entry in sorted(tab_entries, key=lambda item: (item[1]["bbox"][1], item[1]["bbox"][0])):
        _, el, _ = entry
        _, y, _, h = el["bbox"]
        cy = y + h * 0.5
        placed = False
        for row in rows:
            _, r_el, _ = row[0]
            _, ry, _, rh = r_el["bbox"]
            r_cy = ry + rh * 0.5
            if abs(cy - r_cy) <= max(10.0, h * 0.6):
                row.append(entry)
                placed = True
                break
        if not placed:
            rows.append([entry])

    # Infer tab states
    for row in rows:
        for idx_in_row, (orig_idx, el, _) in enumerate(row):
            tab_state, _ = _infer_tab_state(
                gray, el["bbox"], detected_theme,
                tab_entries, row, idx_in_row,
                s5_config.get("tab_horizontal_gap_factor", DEFAULT_TAB_HORIZONTAL_GAP_FACTOR),
                s5_config.get("tab_vertical_tol_factor", DEFAULT_TAB_VERTICAL_TOL_FACTOR),
            )
            updated[orig_idx]["state"] = tab_state
            updated[orig_idx]["active"] = (tab_state == "active")
            updated[orig_idx]["value_status"] = "visual"

    # Infer button enabled state
    for idx, el in enumerate(updated):
        if el.get("type") == "button":
            enabled_state, _ = _infer_button_enabled_state(
                gray, el["bbox"], detected_theme,
                updated, s5_config.get("enabled_contrast_factor", DEFAULT_ENABLED_CONTRAST_FACTOR)
            )
            updated[idx]["enabled"] = enabled_state
            if enabled_state != "unknown":
                el["value_status"] = "visual"

    # --- Build hierarchy ---
    hierarchy = _build_hierarchy(updated, s5_config.get("hierarchy_overlap_threshold", 0.5))

    # Add hierarchy info to elements
    for el in updated:
        elem_id = el["element_id"]
        if elem_id in hierarchy["parent_id"]:
            el["parent_id"] = hierarchy["parent_id"][elem_id]
        el["children_ids"] = hierarchy["children_ids"].get(elem_id, [])

    # Compute summary
    summary_counts = {}
    for el in updated:
        key = f"{el.get('type')}:{el.get('state')}"
        summary_counts[key] = summary_counts.get(key, 0) + 1

    # Generate tree from validated hierarchy (for backward compatibility)
    tree_elements = []
    id_to_el = {el["element_id"]: el for el in updated}

    def build_tree_node(elem_id):
        el = id_to_el[elem_id]
        node = {k: v for k, v in el.items() if k != "children_ids"}
        node["children"] = [build_tree_node(cid) for cid in hierarchy["children_ids"].get(elem_id, [])]
        return node

    for root_id in hierarchy["root_ids"]:
        tree_elements.append(build_tree_node(root_id))

    return {
        "width": img_w,
        "height": img_h,
        "detected_theme": detected_theme,
        "count": len(updated),
        "state_summary": summary_counts,
        "elements": updated,
        "hierarchy": hierarchy,
        "tree": tree_elements,
    }


def save_state_visualization(
    bgr_img: np.ndarray,
    elements: list[dict],
    output_path: Path,
) -> Path:
    vis = bgr_img.copy()
    palette = {
        "text_input": (255, 140, 0),
        "dropdown": (255, 0, 255),
        "date_input": (0, 200, 255),
        "button": (0, 200, 0),
        "checkbox": (255, 255, 0),
        "radio": (0, 165, 255),
        "tab": (255, 0, 128),
        "group_box": (128, 128, 255),
        "panel": (140, 140, 140),
        "label": (0, 255, 128),
        "unknown": (200, 200, 200),
        "unknown_control": (200, 200, 200),
    }

    state_colors = {
        "checked": (0, 255, 0),
        "unchecked": (0, 165, 255),
        "indeterminate": (255, 165, 0),
        "selected": (0, 255, 255),
        "unselected": (128, 128, 128),
        "active": (0, 255, 0),
        "inactive": (128, 128, 128),
        "enabled": (0, 255, 0),
        "disabled": (128, 0, 128),
        "filled": (255, 140, 0),
        "empty": (200, 200, 200),
        "placeholder": (128, 128, 128),
        "display": (0, 255, 128),
        "container": (140, 140, 140),
        "unknown": (200, 200, 200),
    }

    for el in elements:
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        elem_type = el.get("type", "unknown")
        state = el.get("state", "")
        color = palette.get(elem_type, (200, 200, 200))

        thickness = 1 if elem_type in ("panel", "group_box") else 2
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)

        state_color = state_colors.get(state, (255, 255, 255))
        tag = f"{elem_type} [{state}]" if state else elem_type
        if el.get("value"):
            tag = f"{tag}: {str(el['value'])[:18]}"

        text_y = max(12, y - 4) if y >= 16 else min(vis.shape[0] - 4, y + h + 12)
        cv2.putText(
            vis,
            tag,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )

        # Draw state indicator
        if state in state_colors:
            cv2.circle(vis, (x + w - 8, y + 8), 6, state_colors[state], -1)

    cv2.imwrite(str(output_path), vis)
    return output_path


#--standalone debug execution----------------------------------------------

if __name__ == "__main__":
    import sys
    image_path = Path("snapshot1.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(exist_ok=True)
    output_path = debug_dir / f"s5_{image_path.stem}.json"
    vis_path = debug_dir / f"s5_{image_path.stem}_states.png"

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    s4_path = debug_dir / f"s4_{image_path.stem}.json"
    s1_path = debug_dir / f"s1_{image_path.stem}.json"
    s2_path = debug_dir / f"s2_ocr_tesseract_{image_path.stem}.json"

    s4_data = json.loads(s4_path.read_text(encoding="utf-8")) if s4_path.exists() else {}
    s4_elements = s4_data.get("elements", [])

    detected_theme = (
        json.loads(s1_path.read_text(encoding="utf-8")).get("detected_theme", "light")
        if s1_path.exists()
        else "light"
    )

    # Load S2 OCR data for config
    s2_config = {}
    if s2_path.exists():
        s2_data = json.loads(s2_path.read_text(encoding="utf-8"))
        s2_config = {
            "ink_threshold": s2_data.get("ink_threshold", 0.14),
        }

    s5_result = infer_ui_states(
        bgr,
        s4_elements,
        detected_theme=detected_theme,
        config=s2_config,
    )

    save_state_visualization(bgr, s5_result["elements"], vis_path)
    output_path.write_text(
        json.dumps(s5_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved JSON output to {output_path}")
    print(f"Saved state visualization to {vis_path}")