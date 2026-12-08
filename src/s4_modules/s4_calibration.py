from .s4_config import resolve_config
import numpy as np # type: ignore
import cv2 # type: ignore


def calibrate(
    gray, items, text_height, visual_text_height=None, reliable=None, cfg=None
):
    """Use actual foreground rows in OCR crops only when supported by contrast."""
    cfg = cfg or resolve_config()[0]
    raw = float(text_height)
    if not np.isfinite(raw) or raw <= 0:
        raise ValueError("text_height must be finite and positive")
    heights = []
    glyphs = []
    # Deterministic bounded sampling; reject overly narrow or huge observations.
    step = max(1, len(items) // 160)
    for it in items[::step][:160]:
        x, y, w, h = it["bbox"]
        if len(it["text"].strip()) < 2 or w < h * 0.65:
            continue
        heights.append(h)
        roi = gray[y : y + h, x : x + w]
        if roi.size < 9:
            continue
        bg = float(np.median(roi))
        diff = cv2.absdiff(roi, np.full_like(roi, int(bg)))
        q = float(np.percentile(diff, 90))
        if q < 10:
            continue
        fg = diff >= max(8, q * 0.42)
        # Reject rows dominated by long lines and require several foreground pixels.
        density = fg.mean(axis=1)
        rows = np.flatnonzero((density >= 0.035) & (density < 0.85))
        if len(rows) < 3:
            continue
        # Largest contiguous band (avoid isolated border or noise rows).
        bands = np.split(rows, np.where(np.diff(rows) > max(1, int(0.08 * h)))[0] + 1)
        run = max(bands, key=len)
        span = int(run[-1] - run[0] + 1)
        if 0.25 * h <= span <= h:
            glyphs.append(span)
    visual = None
    try:
        v = float(visual_text_height)
        if np.isfinite(v) and v >= 3:
            visual = v
    except (TypeError, ValueError):
        pass
    if len(glyphs) >= 4:
        estimate = float(np.median(glyphs))
        method = "local_glyph_rows"
        if visual is not None and 0.65 <= visual / estimate <= 1.55:
            estimate = float(np.median([estimate, visual]))
            method += "+s2_visual"
    elif visual is not None and reliable is not False:
        estimate = visual
        method = "s2_visual"
    elif heights:
        estimate = float(np.median(heights))
        method = "ocr_bbox_median"
    else:
        estimate = raw
        method = "s2_fallback"
    H = max(3.0, estimate * cfg["geometry_calibration"])
    return H, {
        "method": method,
        "raw_text_height": raw,
        "geometry_text_height": H,
        "glyph_sample_count": len(glyphs),
        "ocr_height_median": float(np.median(heights)) if heights else None,
        "s2_visual_text_height": visual,
        "calibration_reliable": bool(
            len(glyphs) >= 4 or (visual is not None and reliable is True)
        ),
    }

