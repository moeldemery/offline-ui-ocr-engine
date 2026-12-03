"""Scale-aware candidate proposals. No application-specific geometry."""

import cv2 # type: ignore
import numpy as np # type: ignore
from .s4_config import resolve_config


def gray_image(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or not img.size:
        raise ValueError("Expected nonempty uint8 image")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] in (3, 4):
        return cv2.cvtColor(
            img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        )
    raise ValueError("Unsupported image shape")


def intersection(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    return max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))


def _is_inside(inner, outer, pad=0):
    """Full containment, retaining the original keyword argument names."""
    x, y, w, h = inner
    X, Y, W, H = outer
    return (
        x >= X - pad and y >= Y - pad and x + w <= X + W + pad and y + h <= Y + H + pad
    )


def _is_center_inside(inner, outer, pad=2):
    """Legacy center-only containment; does not imply full containment."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    cx = ix + iw * 0.5
    cy = iy + ih * 0.5
    return ox - pad <= cx <= ox + ow + pad and oy - pad <= cy <= oy + oh + pad


def union_bbox(boxes):
    x = min(b[0] for b in boxes)
    y = min(b[1] for b in boxes)
    return [
        x,
        y,
        max(b[0] + b[2] for b in boxes) - x,
        max(b[1] + b[3] for b in boxes) - y,
    ]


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


def _side_coverage(edges, b, H, cfg):
    x, y, w, h = b
    ih, iw = edges.shape
    r = max(1, round(H * cfg["side_band_h"]))

    def band(x0, y0, x1, y1, axis):
        roi = edges[max(0, y0) : min(ih, y1), max(0, x0) : min(iw, x1)]
        return float(np.mean(np.any(roi, axis=axis))) if roi.size else 0.0

    return [
        band(x, y - r, x + w, y + r + 1, 0),
        band(x, y + h - 1 - r, x + w, y + h + r, 0),
        band(x - r, y, x + r + 1, y + h, 1),
        band(x + w - 1 - r, y, x + w + r, y + h, 1),
    ]


def _straight_border_evidence(gray, b, H, cfg):
    if min(gray.shape) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    dx = cv2.absdiff(gray[:, 1:], gray[:, :-1])
    dy = cv2.absdiff(gray[1:, :], gray[:-1, :])
    noise = float(np.median(np.maximum(dx[:-1, :], dy[:, :-1])[::4, ::4]))
    floor = max(cfg["edge_floor"], noise * cfg["edge_noise_multiplier"])
    vertical = np.zeros_like(gray)
    horizontal = np.zeros_like(gray)
    vertical[:, 1:] = (dx >= floor).astype(np.uint8) * 255
    horizontal[1:, :] = (dy >= floor).astype(np.uint8) * 255
    return _side_coverage(cv2.bitwise_or(vertical, horizontal), b, H, cfg)


def _coarse(b, H):
    _, _, w, h = b
    a = w / h
    if 0.72 <= a <= 1.38 and max(w, h) <= 1.9 * H:
        return "small_box"
    if h <= 3.5 * H:
        return "single_row_box"
    return "tall_box" if h <= 12 * H and a >= 1.5 else "container"


def _deduplicate(proposals, H, cfg):
    # Keep outer ring where near-identical, never merge neighbors just because they are close.
    proposals.sort(
        key=lambda c: (
            -c["quality"],
            -c["area"],
            c["bbox"][1],
            c["bbox"][0],
            c["proposal_source"],
        )
    )
    out = []
    buckets = {}
    cell = max(4, int(H))
    for c in proposals:
        b = c["bbox"]
        x, y, w, h = b
        k = (x // cell, y // cell)
        duplicate = None
        for i in range(k[0] - 1, k[0] + 2):
            for j in range(k[1] - 1, k[1] + 2):
                for d in buckets.get((i, j), []):
                    q = d["bbox"]
                    X, Y, W, L = q
                    inter = intersection(b, q)
                    iou = inter / (c["area"] + d["area"] - inter)
                    tol = max(
                        2.0,
                        min(H * max(cfg["dedup_edge_h"], 0.35), min(w, h, W, L) * 0.29),
                    )
                    near = (
                        max(
                            abs(x - X),
                            abs(y - Y),
                            abs(x + w - X - W),
                            abs(y + h - Y - L),
                        )
                        <= tol
                    )
                    if (
                        near
                        or (
                            iou >= cfg["dedup_iou"]
                            and (_is_inside(b, q, tol) or _is_inside(q, b, tol))
                        )
                        or (
                            iou >= 0.52
                            and max(
                                abs((x + w / 2) - (X + W / 2)),
                                abs((y + h / 2) - (Y + L / 2)),
                            )
                            <= 0.30 * H
                            and max(w / W, W / w, h / L, L / h) <= 1.38
                        )
                    ):
                        duplicate = d
                        break
                if duplicate is not None:
                    break
            if duplicate is not None:
                break
        if duplicate is not None:
            duplicate["proposal_sources"] = sorted(
                set(duplicate["proposal_sources"] + [c["proposal_source"]])
            )
            # Preserve curved contour evidence from alternate edge channels.
            if c["circular"] and not duplicate["circular"]:
                duplicate["circular"] = True
            continue
        c["proposal_sources"] = [c["proposal_source"]]
        out.append(c)
        buckets.setdefault(k, []).append(c)
    return out


def detect_geometry_candidates(
    border_img,
    screenshot_img=None,
    text_height=14.0,
    visual_text_height=None,
    geometry_calibration=None,
    min_width=None,
    min_area=None,
    max_angle_deg=None,
    min_rectangularity=None,
    max_stroke_cv=None,
    geometry_config=None,
    ocr_items=None,
    diagnostics=None,
    **kwargs
):
    cfg, _ = resolve_config(geometry_config)
    if geometry_calibration is not None:
        cfg, _ = resolve_config({**cfg, "geometry_calibration": geometry_calibration})
    if min_rectangularity is not None:
        cfg, _ = resolve_config({**cfg, "min_rectangularity": min_rectangularity})
    if max_angle_deg is not None:
        cfg, _ = resolve_config({**cfg, "max_angle_deg": max_angle_deg})
    if (
        not isinstance(border_img, np.ndarray)
        or border_img.ndim != 2
        or border_img.dtype != np.uint8
        or not border_img.size
    ):
        raise ValueError("border_img must be a nonempty uint8 2D array")
    if np.any((border_img != 0) & (border_img != 255)):
        raise ValueError("border_img must be binary 0/255")
    H = float(text_height) * cfg["geometry_calibration"]
    if not np.isfinite(H) or H <= 0:
        raise ValueError("Invalid geometry text height")
    ih, iw = border_img.shape
    min_dim = max(3, round(H * cfg["min_dim_h"]))
    min_area = max(9, H * H * cfg["min_area_h2"])
    proposals = []
    glyph_reject = 0
    raw_count = 0
    items = ocr_items or []
    # Local contrast recovery: oriented finite differences retain subtle borders missed by Canny.
    # Gradient magnitude is polarity-independent. Directional opening suppresses short glyph strokes.
    masks = [("s3", border_img)]
    if screenshot_img is not None:
        gray = gray_image(screenshot_img)
        if gray.shape != border_img.shape:
            raise ValueError("Image and S3 dimensions differ")
        dx = cv2.absdiff(gray[:, 1:], gray[:, :-1])
        dy = cv2.absdiff(gray[1:, :], gray[:-1, :])
        noise = (
            float(np.median(np.maximum(dx[:-1, :], dy[:, :-1])[::4, ::4]))
            if min(gray.shape) > 1
            else 0.0
        )
        floor = max(cfg["edge_floor"], noise * cfg["edge_noise_multiplier"])
        v = np.zeros_like(gray)
        h = np.zeros_like(gray)
        v[:, 1:] = (dx >= floor).astype(np.uint8) * 255
        h[1:, :] = (dy >= floor).astype(np.uint8) * 255
        local_raw = cv2.bitwise_or(v, h)
        del dx, dy
        L = max(3, round(H * cfg["line_length_h"]))
        G = max(2, round(H * cfg["close_gap_h"]))
        v = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
        h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
        lines = cv2.bitwise_or(v, h)
        del v, h
        lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((G, G), np.uint8))
        masks.append(("local_lines", lines))
        masks.append(("local_raw", local_raw))
        masks.append(("combined", cv2.bitwise_or(border_img, lines)))
        if diagnostics is not None:
            diagnostics["local_edge_threshold"] = floor
            diagnostics["local_lines"] = lines
    # Small closing bridges short breaks in outlines but retains independent raw proposals.
    gap = max(1, round(H * cfg["close_gap_h"]))
    gap = 2 * (gap // 2) + 1
    if gap > 1:
        masks.append(
            (
                "s3_closed",
                cv2.morphologyEx(
                    border_img, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8)
                ),
            )
        )
    for name, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        raw_count += len(contours)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            b = [x, y, w, h]
            area = w * h
            if (
                min(w, h) < min_dim
                or area < min_area
                or (w >= iw * 0.98 and h >= ih * 0.98)
            ):
                continue
            ca = cv2.contourArea(cnt)
            rect = ca / max(1, (w - 1) * (h - 1))
            per = cv2.arcLength(cnt, True)
            circ = 4 * np.pi * ca / (per * per) if per else 0.0
            aspect = w / h
            circular = (
                0.75 <= aspect <= 1.33
                and 0.60 <= rect <= 0.94
                and circ >= 0.95
                and max(w, h) <= 2.0 * H
            )
            # A proposal fully inside the (slightly padded) OCR footprint is
            # usually text, not a widget. Require surrounding clearance for a box.
            # Keep genuinely larger outlines and avoid rejecting a control just
            # because a broad OCR line crosses it at its leading boundary.
            glyph = False
            for t in items:
                q = t["bbox"]
                pad = max(1, round(0.20 * H))
                padded = [q[0] - pad, q[1] - pad, q[2] + 2 * pad, q[3] + 2 * pad]
                if (
                    h <= 1.65 * H
                    and intersection(b, padded) >= 0.80 * area
                    and w <= q[2] + 2 * pad
                    and h <= q[3] + 2 * pad
                ):
                    if (
                        screenshot_img is not None
                        and 0.72 <= aspect <= 1.38
                        and min(w, h) >= 0.9 * H
                        and abs(x - q[0]) <= 0.7 * H
                        and q[0] + q[2] >= x + w + H
                        and (
                            min(_straight_border_evidence(gray, b, H, cfg)) >= 0.85
                            or circ >= 0.70            # curved controls (radio buttons)
                        )
                    ):
                        continue
                    glyph = True
                    break
            if glyph:
                glyph_reject += 1
                continue
            sides = _side_coverage(mask, b, H, cfg)
            strong = sum(s >= cfg["side_coverage"] for s in sides)
            if not circular and (
                strong < 3
                or (
                    rect < cfg["min_rectangularity"]
                    and strong < 4
                    and min(w, h) < 2.5 * H
                )
            ):
                continue

            if not circular and strong == 3 and rect < 0.45:
                continue

            if not circular and strong == 4 and rect < 0.35:
                continue
            quality = (
                float(np.mean(sides))
                + 0.15 * min(rect, 1)
                + (0.05 if name == "s3" else 0)
            )
            proposals.append(
                {
                    "bbox": b,
                    "area": area,
                    "type": _coarse(b, H),
                    "quality": round(quality, 4),
                    "side_coverage": dict(
                        zip(
                            ("top", "bottom", "left", "right"),
                            map(lambda s: round(s, 3), sides),
                        )
                    ),
                    "strong_sides": strong,
                    "circular": bool(circular),
                    "circularity": round(circ, 4),
                    "rectangularity": round(rect, 4),
                    "weak_border": strong < 4,
                    "proposal_source": name,
                    "stroke_px": None,
                    "geometry_scale": round(H / 14.0, 4),
                }
            )
    out = _deduplicate(proposals, H, cfg)
    truncated = max(0, len(out) - int(cfg["max_candidates"]))
    out = out[: int(cfg["max_candidates"])]
    out.sort(key=lambda c: (c["bbox"][1], c["bbox"][0], c["area"]))
    for i, c in enumerate(out):
        x, y, w, h = c["bbox"]
        c["candidate_id"] = i
        c["bbox_norm"] = [
            round(x / iw, 4),
            round(y / ih, 4),
            round(w / iw, 4),
            round(h / ih, 4),
        ]
    if diagnostics is not None:
        diagnostics.update(
            raw_contours=raw_count,
            proposals=len(proposals),
            duplicates_removed=len(proposals) - len(out) - truncated,
            candidates_truncated=truncated,
            text_glyphs_rejected=glyph_reject,
        )
    return out
