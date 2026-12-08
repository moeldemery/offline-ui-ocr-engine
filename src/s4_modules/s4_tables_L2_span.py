"""L2 Cell Spanning Detection: merged cell identification."""

from collections import defaultdict


def detect_cell_spans(cells, spanning_candidates, rows, cols, max_span_cells=6):
    """
    Detect and apply cell spanning (colspan/rowspan) for phrases that cover multiple cells.

    Args:
        cells: dict mapping (row, col) -> cell dict
        spanning_candidates: list of (phrase, spanning_cells) tuples
        rows: total number of rows
        cols: total number of columns
        max_span_cells: max cells a single phrase can span before being rejected

    Returns:
        updated cells dict
        span_conflicts: int count of conflicts
    """
    span_conflicts = 0

    for phrase, cell_list in spanning_candidates:
        if len(cell_list) > max_span_cells:
            # Oversized span - likely misaligned grid
            continue

        # Check if any of the covered cells already have text from another phrase
        conflict = False
        for (r, c) in cell_list:
            if (r, c) in cells and cells[(r, c)]["text"]:
                conflict = True
                break

        if conflict:
            span_conflicts += 1
            continue

        # Compute span bounds
        min_row = min(r for r, _ in cell_list)
        max_row = max(r for r, _ in cell_list)
        min_col = min(c for _, c in cell_list)
        max_col = max(c for _, c in cell_list)

        rowspan = max_row - min_row + 1
        colspan = max_col - min_col + 1

        # Assign to top-left cell
        target_cell = cells.get((min_row, min_col))
        if target_cell is None:
            # Create the cell if it doesn't exist
            target_cell = {
                "row": min_row,
                "col": min_col,
                "bbox": [0, 0, 0, 0],  # Will be filled properly by caller
                "text": phrase["text"],
                "confidence": phrase["confidence"],
                "is_header": False,
                "colspan": colspan,
                "rowspan": rowspan,
                "source_phrase_ids": [phrase.get("source_id", -1)],
            }
            cells[(min_row, min_col)] = target_cell
        else:
            target_cell["text"] = phrase["text"]
            target_cell["confidence"] = min(target_cell["confidence"], phrase["confidence"])
            target_cell["colspan"] = colspan
            target_cell["rowspan"] = rowspan
            target_cell["source_phrase_ids"].append(phrase.get("source_id", -1))

        # Mark absorbed cells
        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                if r == min_row and c == min_col:
                    continue
                absorbed = cells.get((r, c))
                if absorbed is None:
                    cells[(r, c)] = {
                        "row": r,
                        "col": c,
                        "bbox": [0, 0, 0, 0],
                        "text": "",
                        "confidence": 0.0,
                        "is_header": False,
                        "colspan": 1,
                        "rowspan": 1,
                        "source_phrase_ids": [],
                        "is_absorbed": True,
                    }
                else:
                    absorbed["is_absorbed"] = True
                    absorbed["text"] = ""

    return cells, span_conflicts
