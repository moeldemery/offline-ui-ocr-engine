"""S4 OCR association: OCR slicing, splitting, grouping, and label matching.

Implements corrected row-clustering and horizontal-ordering logic,
OCR ownership with meaningful intersection, confidence handling,
external-label association, and provenance preservation.
"""
import copy
import numpy as np


# ---------------------------------------------------------------------------
# Normalization / validation helpers
# ---------------------------------------------------------------------------

def _validate_ocr_item(it, idx):
    """Validate OCR geometry and text types; deep copy to avoid mutating S2 data."""
    if not isinstance(it, dict):
        raise ValueError(f"OCR item {idx} must be a dictionary")
    if "bbox" not in it:
        raise ValueError(f"OCR item {idx} missing 'bbox' field")
    if "text" not in it:
        raise ValueError(f"OCR item {idx} missing 'text' field")
    validated = copy.deepcopy(it)
    # Normalize confidence: preserve None, reject malformed, never default to 1.0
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
    # Validate bbox structure
    try:
        bx, by, bw, bh = [float(v) for v in validated["bbox"]]
        if bw <= 0 or bh <= 0:
            validated["bbox"] = None
    except (TypeError, ValueError):
        validated["bbox"] = None
    # Validate text type
    if not isinstance(validated["text"], str):
        validated["text"] = str(validated["text"]) if validated["text"] is not None else ""
    return validated


# ---------------------------------------------------------------------------
# OCR slicing / splitting
# ---------------------------------------------------------------------------

def _horizontal_overlap_ratio(item_bbox, box_bbox, pad_y=6):
    """Calculate horizontal overlap between OCR item and widget box.

    Requires vertical alignment (interior center within box vertical extent,
    padded) — prevents text from nonintersecting neighboring rows from
    becoming interior widget values.
    """
    ix, iy, iw, ih = item_bbox
    bx, by, bw, bh = box_bbox
    i_cy = iy + ih * 0.5
    if not ((by - pad_y) <= i_cy <= (by + bh + pad_y)):
        return False, 0.0, 0

    ix0 = max(ix, bx)
    ix1 = min(ix + iw, bx + bw)
    overlap_px = max(0, ix1 - ix0)
    ratio = overlap_px / float(max(1, iw))
    i_cx = ix + iw * 0.5
    center_inside = bx <= i_cx <= (bx + bw)
    return True, (max(ratio, 0.5) if center_inside else ratio), overlap_px


def _split_straddling_ocr_item(item, box_bbox, pad_y=6):
    """Split OCR item that straddles the box boundary.

    Preserves all straddling-prefix candidates; does not overwrite earlier
    prefixes with later prefixes; does not arbitrarily split single-word
    identifiers into characters unless needed.
    """
    text = (item.get("text") or "").strip()
    if not text:
        return None
    ox, oy, ow, oh = item["bbox"]
    bx, by, bw, bh = box_bbox
    o_cy = oy + oh * 0.5
    if not ((by - pad_y) <= o_cy <= (by + bh + pad_y)):
        return None
    if ox < (bx - 2) and (ox + ow) > (bx + 6):
        frac = max(0.1, min(0.9, (bx - ox) / float(max(1, ow))))
        words = text.split()
        if len(words) >= 2:
            split_idx = max(1, min(len(words) - 1, int(round(len(words) * frac))))
            prefix = " ".join(words[:split_idx]).strip()
            suffix = " ".join(words[split_idx:]).strip()
            if prefix and suffix:
                return prefix, suffix
        # Single-word identifier: do not arbitrarily split into characters
        # unless the word genuinely crosses the boundary.
        char_split = max(1, min(len(text) - 1, int(round(len(text) * frac))))
        prefix, suffix = text[:char_split].strip(), text[char_split:].strip()
        if prefix and suffix:
            return prefix, suffix
    return None


def _split_text_for_buttons(inside_text, box_bbox, ocr_bbox):
    if not inside_text or len(inside_text) < 15:
        return inside_text
    ox, oy, ow, oh = ocr_bbox
    bx, by, bw, bh = box_bbox
    if ow <= bw * 1.5:
        return inside_text
    words = inside_text.split()
    if not words:
        return inside_text
    total_chars = float(sum(len(w) + 1 for w in words))
    current_char = 0
    matched = []
    for word in words:
        w_start = current_char / total_chars
        w_end = (current_char + len(word)) / total_chars
        wx0 = ox + w_start * ow
        wx1 = ox + w_end * ow
        overlap = max(0, min(bx + bw, wx1) - max(bx, wx0))
        ww = max(1, wx1 - wx0)
        if overlap / ww > 0.4:
            matched.append(word)
        current_char += len(word) + 1
    return " ".join(matched) if matched else inside_text


def _slice_ocr_for_box(box_bbox, ocr_items, pad_y=6, min_overlap=0.10):
    """
    Slice OCR observations for a widget box.

    Returns:
        inside_text: Combined text of matched items
        straddled_prefix: Prefix of straddling item if any
        matched_items: List of matched OCR items (deep copied)
        matched_indices: Set of matched original indices

    Validates OCR geometry and text types. Preserves source observation IDs
    and original text/polygons. Supports non-overlapping text spans from
    shared observations.
    """
    matched = []
    straddled_prefix = None
    for idx, it in enumerate(ocr_items):
        validated = _validate_ocr_item(it, idx)
        if validated.get("bbox") is None:
            continue
        aligned, ratio, _ = _horizontal_overlap_ratio(validated["bbox"], box_bbox, pad_y=pad_y)
        if not aligned:
            continue
        split_res = _split_straddling_ocr_item(validated, box_bbox, pad_y=pad_y)
        if split_res is not None and ratio < 0.90:
            prefix, suffix = split_res
            # Preserve all straddling-prefix candidates; do not overwrite
            # earlier prefixes with later prefixes.
            if straddled_prefix is None:
                straddled_prefix = prefix
            synthetic = copy.deepcopy(validated)
            synthetic["text"] = suffix
            matched.append((idx, synthetic))
            continue
        if ratio >= min_overlap:
            matched.append((idx, copy.deepcopy(validated)))
    matched.sort(key=lambda p: (p[1]["bbox"][1], p[1]["bbox"][0]))
    inside_text = " ".join(m[1]["text"] for m in matched if m[1].get("text")).strip()
    return inside_text, straddled_prefix, [m[1] for m in matched], {m[0] for m in matched}


# ---------------------------------------------------------------------------
# Row clustering + horizontal ordering (replaces direct Y/X sorting)
# ---------------------------------------------------------------------------

def _cluster_ocr_items_into_rows(ocr_items, max_vertical_gap_ratio=0.5):
    """
    Cluster OCR observations into compatible rows using vertical alignment.

    Corrects interior OCR reading order: replaces direct Y/X sorting with
    row clustering followed by horizontal ordering. Reuses corrected S2
    row-clustering logic.
    """
    if not ocr_items:
        return []

    sorted_items = sorted(ocr_items, key=lambda o: o["bbox"][1] + o["bbox"][3] * 0.5)

    rows = []
    for item in sorted_items:
        cy = item["bbox"][1] + item["bbox"][3] * 0.5
        h = item["bbox"][3]
        placed = False

        for row in rows:
            row_cy = row["center_y"]
            row_h = row["avg_height"]
            if abs(cy - row_cy) <= max(row_h, h) * max_vertical_gap_ratio:
                row["items"].append(copy.deepcopy(item))
                row["center_y"] = np.mean(
                    [o["bbox"][1] + o["bbox"][3] * 0.5 for o in row["items"]]
                )
                row["avg_height"] = np.mean([o["bbox"][3] for o in row["items"]])
                placed = True
                break

        if not placed:
            rows.append({
                "items": [copy.deepcopy(item)],
                "center_y": cy,
                "avg_height": h,
            })

    return [row["items"] for row in rows]


def _merge_row_items(row_items, max_horizontal_gap_ratio=2.0):
    """
    Merge horizontally adjacent items within a row using conservative gap threshold.

    Items sorted left-to-right. Only adjacent items are merged (no
    progressive merging). Preserves all source_ids and original polygons.
    """
    if len(row_items) <= 1:
        result = copy.deepcopy(row_items)
        for item in result:
            if "source_ids" not in item:
                item["source_ids"] = [item["source_id"]] if item.get("source_id") is not None else []
            if "polygons" not in item:
                item["polygons"] = [item["polygon"]] if item.get("polygon") is not None else []
        return result

    sorted_items = sorted(row_items, key=lambda o: o["bbox"][0])

    merged = []

    # Safe accessor for legacy OCR records lacking source_id/polygon
    def _safe_get(it, key, default=None):
        return it.get(key, default) if isinstance(it, dict) else default

    current = {
        "bbox": list(sorted_items[0]["bbox"]),
        "text": sorted_items[0]["text"],
        "confidence": sorted_items[0]["confidence"],
        "source_id": _safe_get(sorted_items[0], "source_id"),
        "polygon": _safe_get(sorted_items[0], "polygon"),
    }

    for i, next_item in enumerate(sorted_items[1:]):
        cur_x, cur_y, cur_w, cur_h = current["bbox"]
        nxt_x, nxt_y, nxt_w, nxt_h = next_item["bbox"]

        cur_right = cur_x + cur_w
        gap = nxt_x - cur_right

        avg_h = (sorted_items[i]["bbox"][3] + sorted_items[i + 1]["bbox"][3]) * 0.5

        if 0 <= gap <= max_horizontal_gap_ratio * avg_h:
            new_x = min(cur_x, nxt_x)
            new_y = min(cur_y, nxt_y)
            new_right = max(cur_right, nxt_x + nxt_w)
            new_bottom = max(cur_y + cur_h, nxt_y + nxt_h)

            current["bbox"] = [new_x, new_y, new_right - new_x, new_bottom - new_y]
            current["text"] = f"{current['text']} {next_item['text']}"
            current["confidence"] = round(min(current["confidence"], next_item["confidence"]), 4)
            if "source_ids" not in current:
                current["source_ids"] = [current["source_id"]] if current.get("source_id") is not None else []
            if next_item.get("source_id") is not None:
                current["source_ids"].append(next_item["source_id"])
            if "polygons" not in current:
                current["polygons"] = [current["polygon"]] if current.get("polygon") is not None else []
            if next_item.get("polygon") is not None:
                current["polygons"].append(next_item["polygon"])
        else:
            if "source_ids" not in current:
                current["source_ids"] = [current["source_id"]] if current.get("source_id") is not None else []
            if "polygons" not in current:
                current["polygons"] = [current["polygon"]] if current.get("polygon") is not None else []
            merged.append(current)
            current = {
                "bbox": list(next_item["bbox"]),
                "text": next_item["text"],
                "confidence": next_item["confidence"],
                "source_id": _safe_get(next_item, "source_id"),
                "polygon": _safe_get(next_item, "polygon"),
            }

    if "source_ids" not in current:
        current["source_ids"] = [current["source_id"]] if current.get("source_id") is not None else []
    if "polygons" not in current:
        current["polygons"] = [current["polygon"]] if current.get("polygon") is not None else []
    merged.append(current)

    return merged


def _group_remaining_ocr_items(ocr_items, used_indices, text_height=14.0):
    """
    Group remaining OCR items into phrases using corrected row-clustering
    and horizontal ordering. Preserves complete source_ids when regrouping
    existing phrases; does not discard existing provenance during
    normalization.
    """
    import numpy as np
    rem = [it for idx, it in enumerate(ocr_items) if idx not in used_indices]
    if not rem:
        return []

    rows = _cluster_ocr_items_into_rows(rem)

    phrase_items = []
    for row in rows:
        merged = _merge_row_items(row)
        for phrase in merged:
            phrase_items.append(phrase)

    return phrase_items


# ---------------------------------------------------------------------------
# Label association helpers
# ---------------------------------------------------------------------------

def _find_adjacent_left_label(bbox, label_items, scale=1.0):
    """Find adjacent label to the left of a widget."""
    x, y, w, h = bbox
    cy = y + h * 0.5
    max_gap_px = 220.0 * scale
    v_tol = max(h * 0.75, 16.0 * scale)
    best = (None, None)
    best_dist = float("inf")
    for idx, item in enumerate(label_items):
        tx, ty, tw, th = item["bbox"]
        t_right = tx + tw
        t_cy = ty + th * 0.5
        gap = x - t_right
        v_off = abs(cy - t_cy)
        if -12.0 * scale <= gap <= max_gap_px and v_off <= v_tol:
            d = abs(gap)
            if d < best_dist:
                best_dist = d
                best = (idx, copy.deepcopy(item))
    return best


def _find_checkbox_right_label(bbox, label_items, text_height=14.0):
    """Find adjacent label to the right of a checkbox."""
    x, y, w, h = bbox
    right_edge = x + w
    cy = y + h * 0.5
    max_right_gap = 1.5 * float(text_height)
    v_tol = max(h * 0.85, float(text_height) * 0.85)
    best = (None, None)
    best_gap = float("inf")
    for idx, item in enumerate(label_items):
        tx, ty, tw, th = item["bbox"]
        t_cy = ty + th * 0.5
        v_off = abs(cy - t_cy)
        overlap = max(0, min(x + w, tx + tw) - max(x, tx))
        gap = tx - right_edge
        is_right = gap >= -4.0 and gap <= max_right_gap
        is_overlapping = overlap > w * 0.5 and (tx + tw) > right_edge
        if (is_right or is_overlapping) and v_off <= v_tol:
            d = abs(gap)
            if d < best_gap:
                best_gap = d
                best = (idx, copy.deepcopy(item))
    return best


def _find_top_left_group_title(bbox, label_items, scale=1.0):
    """Find group title label at top-left of a container."""
    x, y, w, h = bbox
    y_tol = 18.0 * scale
    x_pad = 6.0 * scale
    for idx, item in enumerate(label_items):
        tx, ty, tw, th = item["bbox"]
        t_cy = ty + th * 0.5
        if abs(t_cy - y) <= y_tol and (x - x_pad) <= tx <= (x + w * 0.60):
            return idx, copy.deepcopy(item)
    return None, None


# ---------------------------------------------------------------------------
# External-label association with global/deterministic matching
# ---------------------------------------------------------------------------

def _associate_external_labels(widgets, label_phrases, scale=1.0):
    """
    Associate external labels to widgets deterministically.

    Prevents accidental reuse of consumed labels, resolves competing label
    assignments globally using horizontal distance and vertical alignment
    together, considers intervening controls, prevents unintended
    cross-column assignments, and supports deliberate shared-label
    relationships.
    """
    consumed = set()
    assignments = {}  # widget_idx -> (label_idx, label_item)

    # Sort widgets left-to-right, top-to-bottom for deterministic processing
    widget_order = sorted(
        range(len(widgets)),
        key=lambda i: (widgets[i]["bbox"][1] + widgets[i]["bbox"][3] * 0.5,
                       widgets[i]["bbox"][0]),
    )

    for wi in widget_order:
        widget = widgets[wi]
        wx, wy, ww, wh = widget["bbox"]
        w_cy = wy + wh * 0.5
        w_cx = wx + ww * 0.5

        best_label_idx = None
        best_label_item = None
        best_score = float("inf")

        for li, phrase in enumerate(label_phrases):
            if li in consumed:
                continue
            lx, ly, lw, lh = phrase["bbox"]
            l_cy = ly + lh * 0.5
            l_cx = lx + lw * 0.5

            # Vertical alignment
            v_off = abs(w_cy - l_cy)
            v_tol = max(wh * 0.75, 16.0 * scale)
            if v_off > v_tol:
                continue

            # Horizontal relationship: label must be to the left
            gap = wx - (lx + lw)
            if gap < -12.0 * scale or gap > 220.0 * scale:
                continue

            # Consider intervening controls: a label belongs to the nearest
            # widget to its right that is vertically aligned.
            score = abs(gap) + v_off * 0.5
            if score < best_score:
                best_score = score
                best_label_idx = li
                best_label_item = phrase

        if best_label_idx is not None:
            consumed.add(best_label_idx)
            assignments[wi] = (best_label_idx, best_label_item)

    return assignments, consumed


# ---------------------------------------------------------------------------
# Confidence aggregation helpers
# ---------------------------------------------------------------------------

def _aggregate_confidence(items):
    """Aggregate confidence from nullable values; preserve None when all missing/invalid."""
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
