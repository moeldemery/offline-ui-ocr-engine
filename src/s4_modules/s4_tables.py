"""Table detection module for S4 classification (L0 + L1)."""

import numpy as np
import cv2
from .s4_geometry import intersection, gray_image


def _blank_text_segments(mask, ocr_items, H, cov_thresh=0.80):
    """Remove horizontal/vertical runs that overlap OCR bboxes for >cov_thresh of their length.
    Structural lines that pass through text (e.g. a row separator under a header) survive
    because their length extends well beyond any single bbox.

    For horizontal mask (h_mask): mask has y coordinate = line position, x = line extent
    For vertical mask (v_mask): mask has x coordinate = line position, y = line extent

    We blank the line segment that falls WITHIN the text bbox, not the whole bbox area.
    """
    out = mask.copy()

    # Determine if this is h_mask or v_mask by checking aspect ratio
    # h_mask is typically wider than tall (horizontal lines), v_mask is taller than wide
    is_h_mask = mask.shape[1] > mask.shape[0]

    for t in ocr_items:
        x, y, w, h = t["bbox"]
        # Expand slightly to catch lines near text boundaries
        pad = max(1, round(0.15 * H))

        if is_h_mask:
            # h_mask: y-axis is line position, x-axis is line extent
            # We need to blank the horizontal line segment that falls within [x, x+w]
            # at the vertical position [y-pad, y+h+pad]
            strip_y0 = max(0, y - pad)
            strip_y1 = min(mask.shape[0], y + h + pad)
            x0 = max(0, x)
            x1 = min(mask.shape[1], x + w)
            if strip_y1 <= strip_y0 or x1 <= x0:
                continue
            # Check coverage of the line segment within the text bbox
            # For h_mask, we check horizontal coverage (along x)
            region = out[strip_y0:strip_y1, x0:x1]
            # Sum along x (line direction) for each y position
            line_coverage = region.sum(axis=1) / 255.0  # per-row line pixels
            line_length = x1 - x0
            if line_length > 0:
                # Fraction of line length covered by text bbox at each y
                frac = line_coverage / line_length
                # If any line within the y-range has > cov_thresh coverage, blank it
                mask_rows = np.where(frac > cov_thresh)[0]
                if len(mask_rows) > 0:
                    # Blank the entire line segment at those y positions within x-range
                    for ry in mask_rows:
                        out[strip_y0 + ry, x0:x1] = 0
        else:
            # v_mask: x-axis is line position, y-axis is line extent
            # We need to blank the vertical line segment that falls within [y, y+h]
            # at the horizontal position [x-pad, x+w+pad]
            strip_x0 = max(0, x - pad)
            strip_x1 = min(mask.shape[1], x + w + pad)
            y0 = max(0, y)
            y1 = min(mask.shape[0], y + h)
            if strip_x1 <= strip_x0 or y1 <= y0:
                continue
            # Check coverage of the line segment within the text bbox
            # For v_mask, we check vertical coverage (along y)
            region = out[y0:y1, strip_x0:strip_x1]
            # Sum along y (line direction) for each x position
            line_coverage = region.sum(axis=0) / 255.0  # per-column line pixels
            line_length = y1 - y0
            if line_length > 0:
                # Fraction of line length covered by text bbox at each x
                frac = line_coverage / line_length
                # If any line within the x-range has > cov_thresh coverage, blank it
                mask_cols = np.where(frac > cov_thresh)[0]
                if len(mask_cols) > 0:
                    # Blank the entire line segment at those x positions within y-range
                    for cx in mask_cols:
                        out[y0:y1, strip_x0 + cx] = 0
    return out


def _extract_segments(mask, axis, H, cfg):
    """Extract line segments from a binary mask (h_mask or v_mask) along given axis.
    axis=0 -> horizontal lines (rows), returns list of y positions
    axis=1 -> vertical lines (cols), returns list of x positions
    """
    if axis == 0:
        # Horizontal: sum along x, find peaks in y
        profile = mask.sum(axis=1)
        length = mask.shape[1]
    else:
        # Vertical: sum along y, find peaks in x
        profile = mask.sum(axis=0)
        length = mask.shape[0]

    # Minimum line length threshold (in pixels along the line direction)
    min_len = int(cfg.get("line_length_h", 0.45) * H)
    # Profile threshold: at least 5% of image dimension in the perpendicular direction
    min_px = max(2, int(length * 0.05))

    # Find all positions where profile exceeds threshold
    peaks = np.where(profile >= min_px)[0]
    if len(peaks) == 0:
        return []

    # Cluster nearby peaks (thin lines appear as isolated peaks, not contiguous runs)
    # Use min_len as clustering tolerance - peaks within min_len pixels belong to same line
    tol = max(min_len, 3)
    clustered = []
    current = [peaks[0]]
    for pos in peaks[1:]:
        if pos - current[-1] <= tol:
            current.append(pos)
        else:
            clustered.append(int(sum(current) / len(current)))
            current = [pos]
    clustered.append(int(sum(current) / len(current)))

    # Don't filter by member count - after morphological opening, each line is typically
    # a single peak. The clustering already groups nearby peaks.
    filtered = clustered

    # For vertical lines (axis=1), require stronger evidence - vertical table separators
    # should span most of the table height. Use a higher threshold.
    if axis == 1:
        # Require at least 80% of table height for vertical separators
        min_px_v = max(min_px, int(mask.shape[0] * 0.8))
        # Re-filter: only keep clusters where the peak had sufficient support
        strong_clusters = []
        for c in filtered:
            # Check if this cluster's member peaks had strong support
            member_peaks = [p for p in peaks if abs(p - c) <= tol]
            # Count peaks with strong support
            strong_count = sum(1 for p in member_peaks if profile[p] >= min_px_v)
            if strong_count >= 1:  # At least one peak with strong support
                strong_clusters.append(c)
        return strong_clusters if strong_clusters else []

    return filtered


def _cluster_positions(positions, H, cfg):
    """Cluster nearby positions (row/col lines) within tolerance."""
    if not positions:
        return []
    tol = int(cfg.get("table_intersection_tol_h", 0.25) * H)
    positions = sorted(positions)
    clustered = []
    current = [positions[0]]
    for pos in positions[1:]:
        if pos - current[-1] <= tol:
            current.append(pos)
        else:
            clustered.append(int(sum(current) / len(current)))
            current = [pos]
    clustered.append(int(sum(current) / len(current)))
    return clustered


def _clamp_grid_to_region(row_ys, col_xs, region, H, cfg):
    """Ensure grid includes outer borders of the table region."""
    x, y, w, h = region
    tol = int(cfg.get("table_intersection_tol_h", 0.25) * H)
    # If topmost line is not within tol of region top, prepend region top as synthetic border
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
    """
    L1: Detect grid lines within a table candidate region.
    Returns (row_ys, col_xs) or None if grid detection fails.
    """
    x, y, w, h = table_bbox
    # Crop masks to table region
    h_crop = h_mask[y:y+h, x:x+w]
    v_crop = v_mask[y:y+h, x:x+w]

    # Blank text segments from masks
    # Filter OCR items that are inside this table region
    table_ocr = []
    for t in ocr_items:
        tx, ty, tw, th = t["bbox"]
        cx, cy = tx + tw / 2, ty + th / 2
        if x <= cx <= x + w and y <= cy <= y + h:
            table_ocr.append(t)

    h_crop = _blank_text_segments(h_crop, table_ocr, H)
    v_crop = _blank_text_segments(v_crop, table_ocr, H)

    # Extract segments
    row_ys_local = _extract_segments(h_crop, axis=0, H=H, cfg=cfg)
    col_xs_local = _extract_segments(v_crop, axis=1, H=H, cfg=cfg)

    # Cluster nearby positions
    row_ys_local = _cluster_positions(row_ys_local, H, cfg)
    col_xs_local = _cluster_positions(col_xs_local, H, cfg)

    # Convert to global coordinates
    row_ys = [y + ry for ry in row_ys_local]
    col_xs = [x + cx for cx in col_xs_local]

    # Clamp to region (add outer borders if missing)
    row_ys, col_xs = _clamp_grid_to_region(row_ys, col_xs, (x, y, w, h), H, cfg)

    # Require at least 2 rows and 2 cols for a valid grid (1 row + 1 col = just borders)
    if len(row_ys) < 3 or len(col_xs) < 3:
        return None

    return row_ys, col_xs


def detect_tables(candidates, phrases, H, cfg, gray, h_mask=None, v_mask=None, ocr_items=None, titles=None):
    """
    Detect tables from geometry candidates using phrase distribution heuristics (L0)
    and optional grid detection (L1).

    A candidate is a table if:
    1. It's a `container` or `tall_box` (h > 2.65*H, w > 3*H)
    2. It contains >= 3 phrases whose y-centres are spread over >= 60% of its height
    3. It contains >= 2 phrases on the same y-band with x-gap >= 2*H
    4. Its side coverage is 0 (no outer border) or >= 3 (bordered panel)
    5. (L0 filter) It has a title assigned (titles dict)

    Returns:
        List of table dicts: [{bbox, candidate_ids, row_ys_est, col_xs_est, phrases, grid, was_l0_only}]
    """
    tables = []
    titles = titles or {}

    for c in candidates:
        bbox = c["bbox"]
        x, y, w, h = bbox

        # L0 Filter: Only titled containers
        if c["candidate_id"] not in titles:
            continue

        # Condition 1: container or tall_box
        is_tall_box = h > 2.65 * H and w > 3 * H
        is_container = c.get("type") == "container" or (
            h > 2.65 * H and
            len(c.get("children", [])) >= 2 and
            any(d["bbox"][3] >= 0.6 * H for d in c.get("children", []))
        )

        if not (is_tall_box or is_container):
            continue

        # Find phrases inside this candidate
        inside_phrases = []
        for p in phrases:
            px, py, pw, ph = p["bbox"]
            cx = px + pw / 2
            cy = py + ph / 2
            if x <= cx <= x + w and y <= cy <= y + h:
                inside_phrases.append(p)

        if len(inside_phrases) < 3:
            continue

        # Condition 2: y-centres spread over >= 60% of height
        y_centers = [py + ph / 2 for p in inside_phrases for py, ph in [(p["bbox"][1], p["bbox"][3])]]
        y_min = min(y_centers)
        y_max = max(y_centers)
        y_spread = y_max - y_min
        if y_spread < 0.6 * h:
            continue

        # Condition 3: >= 2 phrases on same y-band with x-gap >= 2*H
        band_height = H * cfg.get("row_offset_h", 0.42)
        y_bands = {}
        for p in inside_phrases:
            py, ph = p["bbox"][1], p["bbox"][3]
            cy = py + ph / 2
            band_idx = int(cy / band_height)
            if band_idx not in y_bands:
                y_bands[band_idx] = []
            y_bands[band_idx].append(p)

        has_column_structure = False
        for band_phrases in y_bands.values():
            if len(band_phrases) >= 2:
                band_phrases.sort(key=lambda p: p["bbox"][0])
                for i in range(len(band_phrases) - 1):
                    px1 = band_phrases[i]["bbox"][0] + band_phrases[i]["bbox"][2]
                    px2 = band_phrases[i + 1]["bbox"][0]
                    x_gap = px2 - px1
                    if x_gap >= 2 * H:
                        has_column_structure = True
                        break
            if has_column_structure:
                break

        if not has_column_structure:
            continue

        # Condition 4: side coverage is 0 or >= 3
        side_coverage = c.get("side_coverage", {})
        strong_sides = sum(1 for v in side_coverage.values() if v >= cfg.get("side_coverage", 0.55))
        if strong_sides != 0 and strong_sides < 3:
            continue

        # Estimate row y-positions (cluster y-centers)
        row_ys = []
        for p in inside_phrases:
            py, ph = p["bbox"][1], p["bbox"][3]
            cy = py + ph / 2
            found = False
            for ry in row_ys:
                if abs(cy - ry) <= band_height:
                    found = True
                    break
            if not found:
                row_ys.append(cy)
        row_ys_est = sorted(row_ys)

        # Estimate column x-positions (from phrases in the densest y-band)
        col_xs_est = []
        if y_bands:
            densest_band = max(y_bands.values(), key=len)
            for p in densest_band:
                px = p["bbox"][0] + p["bbox"][2] / 2
                found = False
                for cx in col_xs_est:
                    if abs(px - cx) <= H:
                        found = True
                        break
                if not found:
                    col_xs_est.append(px)
            col_xs_est = sorted(col_xs_est)

        table_dict = {
            "bbox": bbox,
            "candidate_ids": [c["candidate_id"]],
            "row_ys_est": row_ys_est,
            "col_xs_est": col_xs_est,
            "phrases": inside_phrases,
            "was_l0_only": True,  # Will be updated if grid detected
        }

        # L1: Grid detection (if masks provided)
        if h_mask is not None and v_mask is not None and ocr_items is not None:
            grid = detect_table_grid(bbox, h_mask, v_mask, ocr_items, H, cfg)
            if grid is not None:
                table_dict["row_ys_est"] = grid[0]
                table_dict["col_xs_est"] = grid[1]
                table_dict["grid"] = grid
                table_dict["was_l0_only"] = False
            else:
                table_dict["grid"] = None

        tables.append(table_dict)

    return tables