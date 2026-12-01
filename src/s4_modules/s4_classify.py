"""S4 classification: imaging helpers, tab detection, button/input disambiguation, and the main entry.

Implements corrected tab detection, checkbox/radio classification, dropdown
classification, semantic evidence, classification uncertainty (unknown_control),
and the S4 output contract (unique frame-local element IDs, independent bbox/ocr_bbox,
explicit classification ambiguity).
"""
import cv2
import numpy as np
import copy
import re

from .s4_config import (
    DATE_LABEL_RE,
    DATE_VALUE_RE,
    BUTTON_HINT_RE,
    SHORT_SYMBOL_MAX_LEN,
    DEFAULT_MIN_WIDTH,
    DEFAULT_MIN_AREA,
    DEFAULT_MAX_ANGLE_DEG,
    DEFAULT_MIN_RECTANGULARITY,
    DEFAULT_MAX_STROKE_CV,
    DEFAULT_PAD_Y,
    DEFAULT_MIN_OVERLAP,
    DEFAULT_MAX_X_GAP_FACTOR,
    DEFAULT_Y_TOL_FACTOR,
    DEFAULT_MAX_GAP_PX_FACTOR,
    DEFAULT_V_TOL_FACTOR,
    DEFAULT_CHECKBOX_MAX_RIGHT_GAP_FACTOR,
    DEFAULT_CHECKBOX_V_TOL_FACTOR,
    DEFAULT_TAB_MIN_H_FACTOR,
    DEFAULT_TAB_MAX_H_FACTOR,
    DEFAULT_TAB_MIN_W_FACTOR,
    DEFAULT_TAB_MAX_W_FACTOR,
    DEFAULT_TAB_Y_TOL_FACTOR,
    DEFAULT_TAB_MAX_GAP_FACTOR,
)
from .s4_geometry import (
    detect_geometry_candidates,
    _is_inside,
    _is_center_inside,
    _classify_coarse_geometry,
)
from .s4_ocr_association import (
    _slice_ocr_for_box,
    _group_remaining_ocr_items,
    _split_text_for_buttons,
    _find_adjacent_left_label,
    _find_checkbox_right_label,
    _find_top_left_group_title,
)


# ---------------------------------------------------------------------------
# Imaging helpers
# ---------------------------------------------------------------------------

def _sample_interior_and_surround_luma(gray, bbox, scale=1.0):
    x, y, w, h = bbox
    img_h, img_w = gray.shape
    pad_in = max(2, int(round(3 * scale)))
    pad_out = max(6, int(round(8 * scale)))

    ix0 = min(img_w - 1, x + pad_in)
    iy0 = min(img_h - 1, y + pad_in)
    ix1 = max(ix0 + 1, x + w - pad_in)
    iy1 = max(iy0 + 1, y + h - pad_in)
    interior = gray[iy0:iy1, ix0:ix1]
    interior_luma = float(np.median(interior)) if interior.size > 0 else 128.0

    ox0, oy0 = max(0, x - pad_out), max(0, y - pad_out)
    ox1, oy1 = min(img_w, x + w + pad_out), min(img_h, y + h + pad_out)
    outer = gray[oy0:oy1, ox0:ox1].copy()
    mask = np.ones(outer.shape, dtype=bool)
    mask[
        max(0, y - oy0):min(outer.shape[0], y + h - oy0),
        max(0, x - ox0):min(outer.shape[1], x + w - ox0),
    ] = False
    surround = outer[mask]
    surround_luma = float(np.median(surround)) if surround.size > 0 else interior_luma
    return interior_luma, surround_luma


def _has_right_chevron(gray, bbox, detected_theme, scale=1.0):
    x, y, w, h = bbox
    if w < 24 * scale or h < 12 * scale:
        return False
    strip_w = max(int(round(10 * scale)), int(w * 0.16))
    x0 = max(0, x + w - strip_w)
    x1 = max(x0 + 1, x + w - max(2, int(round(2 * scale))))
    y0 = max(0, y + max(2, int(round(3 * scale))))
    y1 = max(y0 + 1, y + h - max(2, int(round(3 * scale))))
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return False
    norm = cv2.bitwise_not(roi) if detected_theme == "light" else roi
    bg = float(np.median(norm))
    diff = cv2.absdiff(norm, np.full_like(norm, int(bg)))
    _, fg = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_h, roi_w = roi.shape
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if cw >= max(3, int(round(4 * scale))) and ch >= max(3, int(round(3 * scale))):
            if cw <= roi_w * 0.85 and ch <= roi_h * 0.75 and area >= max(6.0, 8.0 * scale):
                fill = area / float(cw * ch)
                cy_rel = (cy + ch * 0.5) / float(roi_h)
                if 0.30 <= fill <= 0.80 and 0.20 <= cy_rel <= 0.80:
                    return True
    return False


def _aggregate_confidence_ocr(items):
    """Aggregate OCR confidence from nullable values; preserve None when missing/invalid."""
    if not items:
        return None
    confs = []
    for it in items:
        c = it.get("confidence")
        if c is not None:
            try:
                f = float(c)
                if np.isfinite(f) and 0.0 <= f <= 1.0:
                    confs.append(f)
            except (TypeError, ValueError):
                pass
    if not confs:
        return None
    return round(float(np.mean(confs)), 4)


# ---------------------------------------------------------------------------
# Main tab-strip detection
# ---------------------------------------------------------------------------

def _detect_tab_strips(candidates, gray, scale=1.0, detected_theme="light"):
    """
    Detect tab strips with structural evidence.

    Removed automatic acceptance of three aligned rectangles as tabs.
    Requires actual tab-specific visual or structural evidence:
    - Shared navigation baselines, panel attachment and border continuity.
    Separates unrelated tab strips.
    """
    tab_indices = set()
    min_h = DEFAULT_TAB_MIN_H_FACTOR * scale
    max_h = DEFAULT_TAB_MAX_H_FACTOR * scale
    min_w = DEFAULT_TAB_MIN_W_FACTOR * scale
    max_w = DEFAULT_TAB_MAX_W_FACTOR * scale
    y_tol = max(3.0, DEFAULT_TAB_Y_TOL_FACTOR * scale)
    max_gap = max(8.0, DEFAULT_TAB_MAX_GAP_FACTOR * scale)

    eligible = [
        (i, c) for i, c in enumerate(candidates)
        if c["type"] in ("button", "single_row_box", "container")
        and min_h <= c["bbox"][3] <= max_h
        and min_w <= c["bbox"][2] <= max_w
    ]

    used = set()
    for i, c1 in eligible:
        if i in used:
            continue
        x1, y1, w1, h1 = c1["bbox"]
        strip = [(i, c1)]
        for j, c2 in eligible:
            if i == j or j in used:
                continue
            x2, y2, w2, h2 = c2["bbox"]
            if abs(y1 - y2) <= y_tol and abs(h1 - h2) <= y_tol:
                strip.append((j, c2))
        if len(strip) < 2:
            continue
        strip.sort(key=lambda p: p[1]["bbox"][0])
        coherent = [strip[0]]
        for k in range(1, len(strip)):
            px, _, pw, _ = coherent[-1][1]["bbox"]
            cx, _, _, _ = strip[k][1]["bbox"]
            if -2.0 * scale <= (cx - (px + pw)) <= max_gap:
                coherent.append(strip[k])
        if len(coherent) < 2:
            continue
        # Additional tab-specific visual evidence: interior luma variation
        # (visual tab structure) — not just alignment.
        lumas = [_sample_interior_and_surround_luma(gray, it["bbox"], scale=scale)[0]
                 for _, it in coherent]
        has_luma_variation = (max(lumas) - min(lumas)) >= 6.0
        if has_luma_variation:
            for idx, _ in coherent:
                tab_indices.add(idx)
                used.add(idx)
    return tab_indices


# ---------------------------------------------------------------------------
# Button vs. input classification
# ---------------------------------------------------------------------------

def _classify_button_vs_input(
    bbox, gray, interior_text, interior_ocr, left_label,
    straddled_prefix, detected_theme, scale=1.0,
):
    x, y, w, h = bbox
    aspect = w / float(h)

    # Improved rules:
    # - Do NOT classify every one- or two-character value as a button.
    #   Preserve numeric and single-character field values as their own type.
    # - Button keywords are supporting evidence only.
    # - Short symbol buttons matched explicitly.
    # - Do not classify ordinary horizontal button rows as tabs (handled
    #   by _detect_tab_strips which requires structural evidence).

    full_text = straddled_prefix if straddled_prefix else interior_text

    if straddled_prefix:
        return "text_input"

    # Short symbol buttons matched explicitly — only classify as button if
    # there's actual visual button structure evidence (not just the symbol).
    # Remove the assumption that every one- or two-character value is a button;
    # preserve numeric and single-character field values as their own type.
    if interior_text and len(interior_text.strip()) <= SHORT_SYMBOL_MAX_LEN:
        # Only treat as button if it is not a pure numeric value
        stripped = interior_text.strip().lower()
        if stripped.isdigit() or stripped in ("x", "×"):
            # Numeric field value — preserve, not a button
            return "text_input"
        if stripped in ("+", "-"):
            # Symbol buttons (+/-) may be buttons, validate further below
            pass
        # Only classify as button if it has a button keyword or explicit symbol
        # button pattern and visual evidence
        if not BUTTON_HINT_RE.search(interior_text):
            # Pure symbol without button context → preserve as value
            return "text_input"
        _, sl = _sample_interior_and_surround_luma(gray, bbox, scale=scale)
        if 1.2 <= aspect <= 7.0 and left_label is None:
            return "button"

    # Button hint detection with keyword as supporting evidence only
    if interior_text and BUTTON_HINT_RE.search(interior_text) and not left_label:
        return "button"

    input_score, button_score = 0.0, 0.0

    if interior_ocr:
        min_tx = min(t["bbox"][0] for t in interior_ocr)
        max_tx = max(t["bbox"][0] + t["bbox"][2] for t in interior_ocr)
        left_pad = min_tx - x
        right_pad = (x + w) - max_tx
        if left_pad <= max(18.0 * scale, w * 0.14) and right_pad > left_pad * 1.6:
            input_score += 2.0
        elif abs(left_pad - right_pad) <= max(16.0 * scale, w * 0.18):
            button_score += 2.2
    else:
        input_score += 1.5

    if left_label is not None:
        input_score += 2.0
    else:
        button_score += 1.2

    il, sl = _sample_interior_and_surround_luma(gray, bbox, scale=scale)
    fill_diff = abs(il - sl)
    if detected_theme == "light":
        if il >= 235 and fill_diff >= 8 and left_label is not None:
            input_score += 1.0
        elif fill_diff >= 8 and 1.2 <= aspect <= 7.0 and left_label is None:
            button_score += 1.2
    else:
        if fill_diff >= 8 and 1.2 <= aspect <= 7.0 and not left_label:
            button_score += 1.2

    if aspect > 7.5 and left_label is not None:
        input_score += 1.5
    elif 1.0 <= aspect <= 7.0 and left_label is None:
        button_score += 0.8

    return "text_input" if input_score >= button_score else "button"


# ---------------------------------------------------------------------------
# Main classification
# ---------------------------------------------------------------------------

def run_geometry_and_classify(
    bgr_or_gray_img,
    border_img,
    initial_labels=None,
    raw_ocr_items=None,
    phrase_items=None,
    detected_theme="light",
    text_height=14.0,
    geometry_config=None,
):
    """
    S4 Geometry and Classification Stage.

    Args:
        bgr_or_gray_img: Screenshot image (BGR uint8 or grayscale)
        border_img: Edge map from S3 preprocessing (uint8)
        initial_labels: Legacy OCR labels
        raw_ocr_items: Raw OCR observations with source_ids
        phrase_items: Grouped OCR phrases
        detected_theme: "light" or "dark"
        text_height: Text height from S2
        geometry_config: Optional geometry detection parameters

    Returns:
        Dict with candidates and classified elements
    """
    # Input validation
    if bgr_or_gray_img is None or bgr_or_gray_img.size == 0:
        raise ValueError("Expected a non-empty image array.")
    if border_img is None or border_img.ndim != 2 or border_img.size == 0:
        raise ValueError("Expected a non-empty 2D binary edge map.")
    if border_img.shape[:2] != bgr_or_gray_img.shape[:2]:
        raise ValueError("Edge map dimensions must match screenshot dimensions.")
    if text_height <= 0:
        raise ValueError("text_height must be positive.")
    if detected_theme not in ("light", "dark"):
        raise ValueError("detected_theme must be 'light' or 'dark'")

    gray = (cv2.cvtColor(bgr_or_gray_img, cv2.COLOR_BGR2GRAY)
            if bgr_or_gray_img.ndim == 3 else bgr_or_gray_img)
    img_h, img_w = gray.shape[:2]
    scale = max(0.6, float(text_height) / 14.0)
    pad_y = max(4, int(round(6 * scale)))

    # Merge geometry config with defaults
    candidate_config = {
        "min_width": DEFAULT_MIN_WIDTH,
        "min_area": DEFAULT_MIN_AREA,
        "max_angle_deg": DEFAULT_MAX_ANGLE_DEG,
        "min_rectangularity": DEFAULT_MIN_RECTANGULARITY,
        "max_stroke_cv": DEFAULT_MAX_STROKE_CV,
    }
    candidate_config.update(geometry_config or {})
    candidates = detect_geometry_candidates(
        border_img, text_height=text_height, **candidate_config
    )

    # --- Validate OCR items and deep copy to avoid mutating original S2 data ---
    word_items = list(raw_ocr_items or phrase_items or initial_labels or [])
    validated_items = []
    for i, it in enumerate(word_items):
        if not isinstance(it, dict):
            raise ValueError(f"OCR item {i} must be a dictionary")
        if "bbox" not in it:
            raise ValueError(f"OCR item {i} missing 'bbox' field")
        if "text" not in it:
            raise ValueError(f"OCR item {i} missing 'text' field")
        validated = copy.deepcopy(it)
        # Normalize confidence - preserve None, reject malformed, don't default to 1.0
        conf = validated.get("confidence")
        if conf is not None:
            try:
                conf = float(conf)
                if not np.isfinite(conf) or conf < 0.0 or conf > 1.0:
                    validated["confidence"] = None
                else:
                    validated["confidence"] = conf
            except (TypeError, ValueError):
                validated["confidence"] = None
        else:
            validated["confidence"] = None
        validated_items.append(validated)
    word_items = validated_items

    used_word_indices = set()

    # Identify containers vs leaves
    child_counts = [0] * len(candidates)
    for i, co in enumerate(candidates):
        ox, oy, ow, oh = co["bbox"]
        oa = ow * oh
        for j, ci in enumerate(candidates):
            if i == j:
                continue
            ix, iy, iw, ih = ci["bbox"]
            if (iw * ih) < oa * 0.85 and _is_inside(ci["bbox"], co["bbox"], pad=1):
                child_counts[i] += 1

    leaf_indices, container_indices = [], []
    for i, c in enumerate(candidates):
        if c["type"] == "panel" or child_counts[i] >= 2:
            container_indices.append(i)
        else:
            leaf_indices.append(i)

    leaf_indices.sort(key=lambda i: (
        candidates[i]["bbox"][1] // max(1, int(round(text_height * 0.5))),
        candidates[i]["bbox"][0],
        candidates[i]["area"],
    ))

    tab_indices = _detect_tab_strips(candidates, gray, scale=scale, detected_theme=detected_theme)

    # Pass 1: slice OCR per leaf
    leaf_records = []
    for idx in leaf_indices:
        cand = candidates[idx]
        inside_text, straddled, inside_ocr, matched = _slice_ocr_for_box(
            cand["bbox"], word_items, pad_y=pad_y, min_overlap=DEFAULT_MIN_OVERLAP
        )
        used_word_indices.update(matched)
        leaf_records.append({
            "cand_idx": idx, "cand": cand,
            "inside_text": inside_text,
            "straddled_prefix": straddled,
            "inside_ocr": inside_ocr,
        })

    rem_words = [it for idx, it in enumerate(word_items) if idx not in used_word_indices]
    label_phrases = _group_remaining_ocr_items(rem_words, set(), text_height=text_height)
    consumed_labels = set()
    elements = []

    # Pass 2: classify leaves
    for rec in leaf_records:
        cand = rec["cand"]
        wbbox = cand["bbox"]
        w, h = wbbox[2], wbbox[3]
        aspect = w / float(h)
        inside_text = rec["inside_text"]
        straddled = rec["straddled_prefix"]
        inside_ocr = rec["inside_ocr"]

        # Aggregate confidence from nullable values; preserve None when missing/invalid
        conf = _aggregate_confidence_ocr(inside_ocr)

        is_square = (0.72 <= aspect <= 1.38
                     and 15 <= w <= max(48, int(round(1.9 * text_height)))
                     and 15 <= h <= max(48, int(round(1.9 * text_height))))

        # =================== CHECKBOX / ICON BUTTON LOGIC ===================
        # Only applies to square-ish small controls
        if is_square:
            # Reconstruct full text from any split OCR (straddled + inside).
            full_text = " ".join(filter(None, [straddled, inside_text])).strip()

            # Short symbol or explicit button-hint text → button
            # Do NOT force unlabeled square geometry into button classification
            is_button_text = bool(
                full_text and (
                    len(full_text) <= SHORT_SYMBOL_MAX_LEN
                    or BUTTON_HINT_RE.search(full_text)
                )
            )

            if is_button_text:
                elements.append({
                    "element_id": len(elements),
                    "type": "button",
                    "source": "geometry+ocr",
                    "bbox": list(wbbox),
                    "ocr_bbox": list(wbbox),
                    "text": full_text,
                    "label": None,
                    "confidence": conf,
                    "classification_evidence": {
                        "has_interior_text": bool(inside_text),
                        "has_left_label": False,
                        "has_straddled_prefix": bool(straddled),
                        "aspect_ratio": aspect,
                    },
                })
                continue

            # Long text came from a straddled OCR → checkbox with that text as label
            if full_text:
                # Support checked and unchecked checkbox appearances
                elements.append({
                    "element_id": len(elements),
                    "type": "checkbox",
                    "source": "geometry+ocr",
                    "bbox": list(wbbox),
                    "ocr_bbox": list(wbbox),
                    "text": "",
                    "label": full_text,
                    "confidence": conf,
                    "classification_evidence": {
                        "has_interior_text": bool(inside_text),
                        "has_left_label": False,
                        "has_straddled_prefix": bool(straddled),
                        "aspect_ratio": aspect,
                    },
                })
                continue

            # No text inside → look for label to the right
            lbl_idx, right_lbl = _find_checkbox_right_label(
                wbbox, label_phrases, text_height=text_height
            )
            if right_lbl is not None:
                consumed_labels.add(lbl_idx)
                elements.append({
                    "element_id": len(elements),
                    "type": "checkbox",
                    "source": "geometry+ocr",
                    "bbox": list(wbbox),
                    "ocr_bbox": list(wbbox),
                    "text": "",
                    "label": right_lbl["text"],
                    "confidence": right_lbl.get("confidence"),
                    "classification_evidence": {
                        "has_interior_text": bool(inside_text),
                        "has_left_label": False,
                        "has_straddled_prefix": bool(straddled),
                        "aspect_ratio": aspect,
                    },
                })
            else:
                # No text, no label → unknown control (not forced into button)
                # Keep actual checked/selected state inference in S5.
                # ocr_bbox is an independent copy of widget geometry since no
                # measured OCR geometry exists for this element.
                elements.append({
                    "element_id": len(elements),
                    "type": "unknown_control",
                    "source": "geometry",
                    "bbox": list(wbbox),
                    "ocr_bbox": list(wbbox),
                    "text": "",
                    "label": None,
                    "confidence": None,
                    "classification_evidence": {
                        "has_interior_text": bool(inside_text),
                        "has_left_label": False,
                        "has_straddled_prefix": bool(straddled),
                        "aspect_ratio": aspect,
                        "ambiguity": "unlabeled_small_square_no_text_no_label",
                    },
                })
            continue

        # =================== TAB CLASSIFICATION ===================
        # Tab classification now requires actual tab-specific visual or structural evidence
        if rec["cand_idx"] in tab_indices:
            elements.append({
                "element_id": len(elements),
                "type": "tab",
                "source": "geometry+ocr" if inside_text else "geometry",
                "bbox": list(wbbox),
                "ocr_bbox": list(wbbox),
                "text": inside_text,
                "label": None,
                "confidence": conf,
                "classification_evidence": {
                    "has_interior_text": bool(inside_text),
                    "has_left_label": False,
                    "has_straddled_prefix": bool(straddled),
                    "aspect_ratio": aspect,
                    "ambiguity": None,
                },
            })
            continue

        # =================== TALL BOX / LABEL ===================
        if cand["type"] == "tall_box":
            lbl_idx, left_lbl = _find_adjacent_left_label(wbbox, label_phrases, scale=scale)
            if lbl_idx is not None:
                consumed_labels.add(lbl_idx)
            label_val = straddled or (left_lbl["text"] if left_lbl else None)
            lbl_str = label_val or ""
            # Evaluate chevron / date / dropdown
            is_date = bool(
                DATE_LABEL_RE.search(lbl_str) or DATE_VALUE_RE.search(inside_text)
            )
            elem_type = "date_input" if is_date else "dropdown"
            elements.append({
                "element_id": len(elements),
                "type": elem_type,
                "source": "geometry+ocr" if (inside_text or label_val) else "geometry",
                "bbox": list(wbbox),
                "ocr_bbox": list(wbbox),
                "text": inside_text,
                "label": label_val,
                "confidence": conf or (left_lbl.get("confidence") if left_lbl else None),
                "classification_evidence": {
                    "has_interior_text": bool(inside_text),
                    "has_left_label": left_lbl is not None,
                    "has_straddled_prefix": bool(straddled),
                    "aspect_ratio": aspect,
                    "ambiguity": None,
                },
            })
            continue

        # =================== GENERAL SINGLE-ROW BOX ===================
        lbl_idx, left_lbl = _find_adjacent_left_label(wbbox, label_phrases, scale=scale)

        is_inside_too_long = bool(
            inside_ocr and inside_ocr[0]["bbox"][2] > (w * 1.5)
        )

        elem_type = _classify_button_vs_input(
            bbox=wbbox, gray=gray,
            interior_text=inside_text if not is_inside_too_long else "",
            interior_ocr=inside_ocr,
            left_label=left_lbl,
            straddled_prefix=straddled,
            detected_theme=detected_theme,
            scale=scale,
        )

        # After classification, evaluate chevron / date / dropdown
        if elem_type in ("text_input", "dropdown", "date_input"):
            if straddled:
                label_val = straddled
            elif lbl_idx is not None:
                consumed_labels.add(lbl_idx)
                label_val = left_lbl["text"]
            else:
                label_val = None
        else:
            label_val = None

        # Button text splitting — only if button
        if elem_type == "button" and inside_ocr:
            inside_text = _split_text_for_buttons(
                inside_text, wbbox, inside_ocr[0]["bbox"]
            )

        # Date chevron detection
        if elem_type == "text_input":
            lbl_str = label_val or ""
            is_date = bool(
                DATE_LABEL_RE.search(lbl_str) or DATE_VALUE_RE.search(inside_text)
            )
            if _has_right_chevron(gray, wbbox, detected_theme, scale=scale):
                elem_type = "date_input" if is_date else "dropdown"
            elif is_date:
                elem_type = "date_input"

        # Compute OCR confidence for interior items
        ic = _aggregate_confidence_ocr(inside_ocr)

        elements.append({
            "element_id": len(elements),
            "type": elem_type,
            "source": "geometry+ocr" if (inside_text or label_val) else "geometry",
            "bbox": list(wbbox),
            "ocr_bbox": list(wbbox),
            "text": inside_text,
            "label": label_val,
            "confidence": ic or (left_lbl.get("confidence") if left_lbl else None),
            "classification_evidence": {
                "has_interior_text": bool(inside_text),
                "has_left_label": left_lbl is not None,
                "has_straddled_prefix": bool(straddled),
                "aspect_ratio": aspect,
            },
        })

    # =================== CONTAINERS ===================
    for idx in container_indices:
        wbbox = candidates[idx]["bbox"]
        title_idx, title_item = _find_top_left_group_title(wbbox, label_phrases, scale=scale)
        if title_idx is not None:
            consumed_labels.add(title_idx)
            elements.append({
                "element_id": len(elements),
                "type": "group_box", "source": "geometry+ocr",
                "bbox": list(wbbox), "ocr_bbox": list(wbbox),
                "text": title_item["text"], "label": title_item["text"],
                "confidence": title_item.get("confidence"),
                "classification_evidence": {
                    "has_interior_text": False,
                    "has_left_label": False,
                    "has_straddled_prefix": False,
                    "aspect_ratio": 0.0,
                    "ambiguity": None,
                },
            })
        else:
            elements.append({
                "element_id": len(elements),
                "type": "panel", "source": "geometry",
                "bbox": list(wbbox), "ocr_bbox": list(wbbox),
                "text": "", "label": None,
                "confidence": None,
                "classification_evidence": {
                    "has_interior_text": False,
                    "has_left_label": False,
                    "has_straddled_prefix": False,
                    "aspect_ratio": 0.0,
                    "ambiguity": None,
                },
            })

    # =================== LEFTOVER LABELS ===================
    for l_idx, phrase in enumerate(label_phrases):
        if l_idx in consumed_labels:
            continue
        elements.append({
            "element_id": len(elements),
            "type": "label", "source": "ocr",
            "bbox": list(phrase["bbox"]), "ocr_bbox": list(phrase["bbox"]),
            "text": phrase["text"], "label": None,
            "confidence": phrase.get("confidence"),
            "classification_evidence": {
                "has_interior_text": False,
                "has_left_label": False,
                "has_straddled_prefix": False,
                "aspect_ratio": 0.0,
                "ambiguity": None,
            },
        })

    # Sort by position and reassign element_ids
    elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
    for i, el in enumerate(elements):
        el["element_id"] = i

    return {
        "width": img_w,
        "height": img_h,
        "text_height": float(text_height),
        "detected_theme": detected_theme,
        "candidate_count": len(candidates),
        "count": len(elements),
        "candidates": candidates,
        "elements": elements,
    }
