"""L2 Cell Assignment: phrase-to-cell mapping for confirmed table grids."""

import numpy as np


def _overlap_ratio(phrase_bbox, cell_range):
    """Compute overlap ratio of phrase with a cell range."""
    px, py, pw, ph = phrase_bbox
    start, end = cell_range
    overlap = max(0, min(px + pw, end) - max(px, start))
    return overlap / max(pw, 1)


def _assign_phrase_to_cell(phrase, row_ys, col_xs):
    """
    Assign a phrase to a cell based on center point and overlap.

    Returns (row_idx, col_idx, row_overlap, col_overlap) or None if unassigned.
    """
    px, py, pw, ph = phrase["bbox"]
    cx = px + pw / 2
    cy = py + ph / 2

    # Find row by center Y
    row_idx = None
    for i in range(len(row_ys) - 1):
        if row_ys[i] <= cy < row_ys[i + 1]:
            row_idx = i
            break

    # Find col by center X
    col_idx = None
    for j in range(len(col_xs) - 1):
        if col_xs[j] <= cx < col_xs[j + 1]:
            col_idx = j
            break

    # Handle stray phrases outside grid
    if row_idx is None or col_idx is None:
        return None

    # Compute overlap ratios
    row_range = (row_ys[row_idx], row_ys[row_idx + 1])
    col_range = (col_xs[col_idx], col_xs[col_idx + 1])

    vert_overlap = _overlap_ratio(phrase["bbox"], row_range)
    horiz_overlap = _overlap_ratio(phrase["bbox"], col_range)

    # If overlaps too low, mark as potential spanning candidate
    if vert_overlap < 0.5 or horiz_overlap < 0.5:
        return None

    return row_idx, col_idx, vert_overlap, horiz_overlap


def _get_spanning_cells(phrase, row_ys, col_xs, min_overlap=0.20):
    """
    Get all cells that a phrase significantly overlaps.
    Returns list of (row_idx, col_idx) pairs.
    """
    px, py, pw, ph = phrase["bbox"]
    area = pw * ph
    if area <= 0:
        return []

    cells = []
    for i in range(len(row_ys) - 1):
        row_range = (row_ys[i], row_ys[i + 1])
        vert_ov = _overlap_ratio(phrase["bbox"], row_range)
        if vert_ov < min_overlap:
            continue
        for j in range(len(col_xs) - 1):
            col_range = (col_xs[j], col_xs[j + 1])
            horiz_ov = _overlap_ratio(phrase["bbox"], col_range)
            if horiz_ov >= min_overlap:
                cells.append((i, j))

    return cells


def assign_phrases_to_cells(phrases, row_ys, col_xs, min_overlap=0.20):
    """
    Main entry point: assign all phrases to grid cells.

    Returns:
        cells: dict mapping (row, col) -> cell dict
        unassigned: list of phrases that couldn't be assigned
        spanning_candidates: list of phrases that span multiple cells
    """
    cells = {}
    unassigned = []
    spanning_candidates = []

    for phrase in phrases:
        result = _assign_phrase_to_cell(phrase, row_ys, col_xs)

        if result is None:
            # Check if it's a spanning candidate
            spanning = _get_spanning_cells(phrase, row_ys, col_xs, min_overlap)
            if len(spanning) >= 2:
                spanning_candidates.append((phrase, spanning))
            else:
                unassigned.append(phrase)
            continue

        row_idx, col_idx, vert_ov, horiz_ov = result

        # Handle multiple phrases in same cell (concatenate later)
        key = (row_idx, col_idx)
        if key not in cells:
            cells[key] = {
                "row": row_idx,
                "col": col_idx,
                "bbox": [
                    col_xs[col_idx],
                    row_ys[row_idx],
                    col_xs[col_idx + 1] - col_xs[col_idx],
                    row_ys[row_idx + 1] - row_ys[row_idx],
                ],
                "text": "",
                "confidence": phrase["confidence"],
                "is_header": False,
                "colspan": 1,
                "rowspan": 1,
                "source_phrase_ids": [],
                "_phrases": [],
            }

        cell = cells[key]
        cell["_phrases"].append(phrase)
        cell["source_phrase_ids"].append(phrase.get("source_id", -1))
        cell["confidence"] = min(cell["confidence"], phrase["confidence"])

    # Concatenate text for cells with multiple phrases
    for cell in cells.values():
        if cell["_phrases"]:
            cell["text"] = " ".join(p["text"] for p in cell["_phrases"])
        del cell["_phrases"]

    return cells, unassigned, spanning_candidates
