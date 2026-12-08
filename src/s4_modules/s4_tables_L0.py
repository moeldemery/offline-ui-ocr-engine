"""S4 L0 table candidate selection; L1 confirms candidates using grid lines.

OCR may miss a title or leave most rows empty, so L0 uses only candidate size
to select regions for grid verification. A region is emitted as a table only
when L1 finds a sufficiently dense row and column grid.
"""


def detect_tables_L0(candidates, phrases, H):
    """Select large regions for L1 grid verification."""
    tables = []

    for c in candidates:
        bbox = c["bbox"]
        x, y, w, h = bbox

        # A table candidate must be large enough to contain multiple rows/columns.
        is_tall_box = h > 2.65 * H and w > 3 * H
        is_container = c.get("type") == "container" or (
            h > 2.65 * H
            and len(c.get("children", [])) >= 2
            and any(d["bbox"][3] >= 0.6 * H for d in c.get("children", []))
        )
        if not (is_tall_box or is_container):
            continue

        # Keep OCR phrases for table output; they are not required for grid
        # detection because OCR can miss sparse or empty cells.
        inside_phrases = []
        for p in phrases:
            px, py, pw, ph = p["bbox"]
            cx, cy = px + pw / 2, py + ph / 2
            if x <= cx <= x + w and y <= cy <= y + h:
                inside_phrases.append(p)

        tables.append(
            {
                "bbox": bbox,
                "candidate_ids": [c["candidate_id"]],
                "phrases": inside_phrases,
                "was_l0_only": True,   # L1 flips to False on grid success
                "row_ys_est": [],      # populated by L1 only
                "col_xs_est": [],      # populated by L1 only
                "grid": None,          # populated by L1 only
            }
        )

    return tables