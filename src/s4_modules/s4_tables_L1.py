"""S4 L1 Table Grid Detection: confirm L0 candidates via grid lines.

For each L0 candidate, extract horizontal/vertical line segments from the
line masks, cluster them, and require:
- >= min_rows+1 horizontal lines, each spanning >= 80% of table width
- >= min_cols+1 vertical lines, each spanning >= 80% of table height

On success: populates row_ys_est, col_xs_est, grid; sets was_l0_only=False.
On failure: leaves the candidate with was_l0_only=True (classification stage
reclassifies it as panel/group_box).
"""

import numpy as np
import cv2


def _blank_text_segments(mask, ocr_items, H, is_horizontal, cov_thresh=0.80):
    """Remove line runs covered by text for >cov_thresh of their length.

    Structural lines that pass through text (e.g. a row separator under a
    header) survive because their length extends well beyond any single bbox.

    is_horizontal MUST be passed explicitly — both h_mask and v_mask share
    the same (image_h, image_w) shape, so orientation cannot be inferred
    from shape alone (this was a latent bug in the previous implementation).
    """
    out = mask.copy()

    for t in ocr_items:
        x, y, w, h = t["bbox"]
        pad = max(1, round(0.15 * H))

        if is_horizontal:
            strip_y0 = max(0, y - pad)
            strip_y1 = min(mask.shape[0], y + h + pad)
            if strip_y1 <= strip_y0:
                continue
            strip = out[strip_y0:strip_y1, :]
            line_lengths = np.count_nonzero(strip, axis=1)
            x0 = max(0, x)
            x1 = min(mask.shape[1], x + w)
            if x1 <= x0:
                continue
            for i, ry in enumerate(range(strip_y0, strip_y1)):
                line_length = line_lengths[i]
                if line_length == 0:
                    continue
                text_coverage = np.count_nonzero(out[ry, x0:x1])
                left_ext = x0
                right_ext = mask.shape[1] - x1
                extends_both = (
                    left_ext > 0.1 * line_length
                    and right_ext > 0.1 * line_length
                )
                if text_coverage / line_length > cov_thresh and not extends_both:
                    out[ry, x0:x1] = 0
        else:
            strip_x0 = max(0, x - pad)
            strip_x1 = min(mask.shape[1], x + w + pad)
            if strip_x1 <= strip_x0:
                continue
            strip = out[:, strip_x0:strip_x1]
            line_lengths = np.count_nonzero(strip, axis=0)
            y0 = max(0, y)
            y1 = min(mask.shape[0], y + h)
            if y1 <= y0:
                continue
            for i, cx in enumerate(range(strip_x0, strip_x1)):
                line_length = line_lengths[i]
                if line_length == 0:
                    continue
                text_coverage = np.count_nonzero(out[y0:y1, cx])
                top_ext = y0
                bottom_ext = mask.shape[0] - y1
                extends_both = (
                    top_ext > 0.1 * line_length
                    and bottom_ext > 0.1 * line_length
                )
                if text_coverage / line_length > cov_thresh and not extends_both:
                    out[y0:y1, cx] = 0

    return out


def _extract_segments(mask, axis, H, cfg):
    """Extract horizontal (axis=0) or vertical (axis=1) segments."""
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    min_len = int(cfg.get("table_min_cell_w_h", 2.0) * H)
    # Rasterized 1-2 px strokes commonly occupy 2-3 pixels after drawing.
    max_thickness = max(
        3, int(np.ceil(cfg.get("table_line_thickness_h", 0.08) * H))
    )
    segments = []
    for i in range(1, num_labels):
        x_min, y_min, w, h, _ = stats[i]
        if axis == 0:
            if w >= min_len and h <= max_thickness:
                segments.append((int(centroids[i][1]), x_min, x_min + w))
        else:
            if h >= min_len and w <= max_thickness:
                segments.append((int(centroids[i][0]), y_min, y_min + h))
    return segments


def _cluster_positions(segments, H, cfg):
    """Cluster nearby segments by center position; union their spans."""
    if not segments:
        return []
    tol = int(cfg.get("table_intersection_tol_h", 0.25) * H)
    segments = sorted(segments, key=lambda s: s[0])
    clusters = []
    centers = [segments[0][0]]
    start, end = segments[0][1], segments[0][2]
    for center, s, e in segments[1:]:
        if center - centers[-1] <= tol:
            centers.append(center)
            start = min(start, s)
            end = max(end, e)
        else:
            clusters.append((int(sum(centers) / len(centers)), start, end))
            centers = [center]
            start, end = s, e
    clusters.append((int(sum(centers) / len(centers)), start, end))
    return clusters


def _merge_adjacent_positions(positions, tol):
    if not positions:
        return []
    positions = sorted(positions)
    merged = [positions[0]]
    for pos in positions[1:]:
        if pos - merged[-1] < tol:
            merged[-1] = int((merged[-1] + pos) / 2)
        else:
            merged.append(pos)
    return merged


def _clamp_grid_to_region(row_ys, col_xs, region, H, cfg):
    """Ensure grid includes outer borders of the table region."""
    x, y, w, h = region
    tol = int(cfg.get("table_intersection_tol_h", 0.25) * H)
    if not row_ys or row_ys[0] - y > tol:
        row_ys.insert(0, y)
    if not row_ys or (y + h) - row_ys[-1] > tol:
        row_ys.append(y + h)
    if not col_xs or col_xs[0] - x > tol:
        col_xs.insert(0, x)
    if not col_xs or (x + w) - col_xs[-1] > tol:
        col_xs.append(x + w)
    return row_ys, col_xs


def detect_table_grid(table_bbox, h_mask, v_mask, ocr_items, H, cfg):
    """Detect grid lines within a candidate region.

    Returns (row_ys, col_xs) or None if the grid is too sparse.
    """
    x, y, w, h = table_bbox
    margin = int(cfg.get("table_region_margin_h", 0.15) * H)
    y0 = max(0, y - margin)
    y1 = min(h_mask.shape[0], y + h + margin)
    x0 = max(0, x - margin)
    x1 = min(h_mask.shape[1], x + w + margin)

    h_crop = h_mask[y0:y1, x0:x1]
    v_crop = v_mask[y0:y1, x0:x1]

    # Filter OCR items inside this region
    region_ocr = []
    for t in ocr_items:
        tx, ty, tw, th = t["bbox"]
        cx, cy = tx + tw / 2, ty + th / 2
        if x <= cx <= x + w and y <= cy <= y + h:
            region_ocr.append(t)

    # Blank text portions (explicit orientation — see docstring)
    h_crop = _blank_text_segments(h_crop, region_ocr, H, is_horizontal=True)
    v_crop = _blank_text_segments(v_crop, region_ocr, H, is_horizontal=False)

    h_segments = _extract_segments(h_crop, axis=0, H=H, cfg=cfg)
    v_segments = _extract_segments(v_crop, axis=1, H=H, cfg=cfg)

    h_clusters = _cluster_positions(h_segments, H, cfg)
    v_clusters = _cluster_positions(v_segments, H, cfg)

    row_ys = [y0 + pos for pos, start, end in h_clusters if (end - start) >= 0.8 * w]
    col_xs = [x0 + pos for pos, start, end in v_clusters if (end - start) >= 0.8 * h]

    tol = int(cfg.get("table_intersection_tol_h", 0.25) * H)
    row_ys = sorted(set(_merge_adjacent_positions(row_ys, tol)))
    col_xs = sorted(set(_merge_adjacent_positions(col_xs, tol)))
    row_ys, col_xs = _clamp_grid_to_region(row_ys, col_xs, (x, y, w, h), H, cfg)

    min_rows = cfg.get("table_min_rows", 2)
    min_cols = cfg.get("table_min_cols", 2)
    if len(row_ys) < min_rows + 1 or len(col_xs) < min_cols + 1:
        return None

    return row_ys, col_xs


def refine_tables_with_grid(tables_l0, h_mask, v_mask, ocr_items, H, cfg):
    """Run L1 grid detection on L0 candidates. Mutates and returns the list.

    Candidates whose grid detection fails keep was_l0_only=True; the
    classification stage reclassifies them as panel/group_box.
    """
    for table in tables_l0:
        grid = detect_table_grid(table["bbox"], h_mask, v_mask, ocr_items, H, cfg)
        if grid is not None:
            table["row_ys_est"] = grid[0]
            table["col_xs_est"] = grid[1]
            table["grid"] = grid
            table["was_l0_only"] = False
    return tables_l0