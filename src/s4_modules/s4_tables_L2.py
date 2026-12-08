"""L2 Table Semantics Orchestrator: cell-level structure extraction from confirmed grids.

This module provides the `enrich_tables_with_l2` function which adds semantic
structure (cells, headers, types, spanning) to L1-confirmed table grids.
"""

from .s4_tables_L2_cells import assign_phrases_to_cells
from .s4_tables_L2_headers import (
    detect_header_row,
    detect_header_col,
    apply_types_to_structured_rows,
    compute_l2_confidence,
)
from .s4_tables_L2_span import detect_cell_spans


def _build_structured_rows(cells, rows, cols, has_header_row):
    """Build structured row dicts from cell grid."""
    if rows <= 0 or cols <= 0:
        return []

    # Determine headers
    if has_header_row:
        headers = []
        for j in range(cols):
            cell = cells.get((0, j))
            headers.append(cell["text"] if cell and cell["text"] else f"col_{j}")
        start_row = 1
    else:
        headers = [f"col_{j}" for j in range(cols)]
        start_row = 0

    structured = []
    for i in range(start_row, rows):
        row_dict = {}
        row_empty = True
        for j in range(cols):
            cell = cells.get((i, j))
            val = cell["text"] if cell and cell["text"] else ""
            if val:
                row_empty = False
            row_dict[headers[j]] = val
        if not row_empty:
            structured.append(row_dict)

    return structured


def _flatten_cells_to_list(cells, rows, cols):
    """Convert cells dict to ordered list for output."""
    cell_list = []
    for i in range(rows):
        for j in range(cols):
            cell = cells.get((i, j))
            if cell:
                # Remove internal fields
                out = {k: v for k, v in cell.items() if not k.startswith("_")}
                cell_list.append(out)
            else:
                # Empty cell
                cell_list.append({
                    "row": i,
                    "col": j,
                    "bbox": [0, 0, 0, 0],
                    "text": "",
                    "confidence": 0.0,
                    "is_header": False,
                    "colspan": 1,
                    "rowspan": 1,
                    "source_phrase_ids": [],
                })
    return cell_list


def enrich_tables_with_l2(tables, ocr_items, H, cfg, diagnostics=None):
    """
    Main entry point: enrich L1-confirmed tables with L2 semantics.

    Args:
        tables: List of L1 table dicts (must have grid, row_ys_est, col_xs_est)
        ocr_items: Raw OCR items from S2 (for phrase text)
        H: Calibrated text height
        cfg: Configuration dict (from config["s4_geometry"])
        diagnostics: Optional dict to accumulate diagnostics

    Returns:
        Tables with "l2" key added (mutated in place)
    """
    if not tables:
        return tables

    l2_cfg = {
        "l2_min_cells": cfg.get("l2_min_cells", 4),
        "l2_span_min_overlap": cfg.get("l2_span_min_overlap", 0.20),
        "l2_header_row_numeric_check": cfg.get("l2_header_row_numeric_check", True),
        "l2_type_majority_threshold": cfg.get("l2_type_majority_threshold", 0.6),
    }

    for table in tables:
        # Skip L0-only tables (no grid confirmed)
        if table.get("was_l0_only", True) or not table.get("grid"):
            if diagnostics is not None:
                diagnostics.setdefault("l2_skipped", []).append({
                    "candidate_id": table["candidate_ids"][0] if table.get("candidate_ids") else -1,
                    "reason": "no_grid_or_l0_only",
                })
            continue

        grid = table["grid"]
        row_ys, col_xs = grid
        rows = len(row_ys) - 1
        cols = len(col_xs) - 1

        # Skip degenerate grids
        if rows < 1 or cols < 1 or (rows * cols) < l2_cfg["l2_min_cells"]:
            if diagnostics is not None:
                diagnostics.setdefault("l2_skipped", []).append({
                    "candidate_id": table["candidate_ids"][0] if table.get("candidate_ids") else -1,
                    "reason": f"grid_too_small_{rows}x{cols}",
                })
            continue

        # Get phrases inside this table
        phrases = table.get("phrases", [])
        if not phrases:
            if diagnostics is not None:
                diagnostics.setdefault("l2_skipped", []).append({
                    "candidate_id": table["candidate_ids"][0] if table.get("candidate_ids") else -1,
                    "reason": "no_phrases",
                })
            continue

        try:
            # Step 1: Assign phrases to cells
            min_overlap = l2_cfg["l2_span_min_overlap"]
            cells, unassigned, spanning_candidates = assign_phrases_to_cells(
                phrases, row_ys, col_xs, min_overlap
            )

            # Step 2: Detect spanning (merged) cells
            cells, span_conflicts = detect_cell_spans(
                cells, spanning_candidates, rows, cols
            )

            # Step 3: Detect headers and infer types
            has_header_row, column_types = detect_header_row(
                cells, row_ys, col_xs, rows, cols, l2_cfg
            )
            has_header_col = detect_header_col(cells, row_ys, col_xs, rows, cols)

            # Step 4: Build structured rows
            structured_rows = _build_structured_rows(cells, rows, cols, has_header_row)

            # Step 5: Apply type casting
            structured_rows = apply_types_to_structured_rows(
                structured_rows, column_types, has_header_row
            )

            # Step 6: Mark header cells
            if has_header_row:
                for j in range(cols):
                    cell = cells.get((0, j))
                    if cell:
                        cell["is_header"] = True
            if has_header_col:
                for i in range(rows):
                    cell = cells.get((i, 0))
                    if cell:
                        cell["is_header"] = True

            # Step 7: Compute confidence
            phrases_assigned = sum(len(c.get("source_phrase_ids", [])) for c in cells.values())
            l2_confidence = compute_l2_confidence(
                cells, rows, cols, phrases_assigned, unassigned,
                spanning_candidates, column_types
            )

            # Build L2 output
            table["l2"] = {
                "cells": _flatten_cells_to_list(cells, rows, cols),
                "rows": rows,
                "cols": cols,
                "has_header_row": has_header_row,
                "has_header_col": has_header_col,
                "column_types": column_types,
                "structured_rows": structured_rows,
                "l2_confidence": l2_confidence,
                "diagnostics": {
                    "phrases_assigned": phrases_assigned,
                    "phrases_unassigned": len(unassigned),
                    "phrases_spanning": len(spanning_candidates),
                    "cell_fill_ratio": sum(1 for c in cells.values() if c["text"]) / max(rows * cols, 1),
                    "span_conflicts": span_conflicts,
                }
            }

            if diagnostics is not None:
                diagnostics.setdefault("l2_enriched", []).append({
                    "candidate_id": table["candidate_ids"][0] if table.get("candidate_ids") else -1,
                    "rows": rows,
                    "cols": cols,
                    "confidence": l2_confidence,
                })

        except Exception as e:
            # Graceful degradation: log error, leave table without L2
            if diagnostics is not None:
                diagnostics.setdefault("l2_errors", []).append({
                    "candidate_id": table["candidate_ids"][0] if table.get("candidate_ids") else -1,
                    "error": str(e),
                })

    return tables


# Standalone runner for development
if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    # Usage: python -m src.s4_modules.s4_tables_L2 <s4_json_path> [output_path]
    if len(sys.argv) < 2:
        print("Usage: python -m src.s4_modules.s4_tables_L2 <s4_json_path> [output_path]")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"Input not found: {input_path}")
        sys.exit(1)

    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else input_path.with_name(
        input_path.stem + "_l2.json"
    )

    with open(input_path, "r", encoding="utf-8") as f:
        s4_data = json.load(f)

    # Extract tables from S4 output
    tables = [e for e in s4_data.get("elements", []) if e["type"] == "table"]

    # Need OCR items and H from S4 data
    # For standalone, we need to load the original S2 data or reconstruct
    # This is a simplified version - full pipeline should call via s4_classify.py
    print(f"Found {len(tables)} tables in {input_path}")
    print("Note: Standalone L2 requires S2 data (phrases, H). Use s4_geometry_and_classify for full pipeline.")

    # Try to find ocr_items from evidence if available
    ocr_items = []
    H = 14.0
    cfg = {
        "l2_min_cells": 4,
        "l2_span_min_overlap": 0.20,
        "l2_header_row_numeric_check": True,
        "l2_type_majority_threshold": 0.6,
    }

    # This would normally come from S4 pipeline integration
    # For now just show what tables exist
    for t in tables:
        print(f"  Table: bbox={t['bbox']}, phrases={len(t.get('phrases', []))}, "
              f"grid={'yes' if t.get('grid') else 'no'}, was_l0_only={t.get('was_l0_only', True)}")

    # Write output (original + L2 if we had data)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(s4_data, f, ensure_ascii=False, indent=2)

    print(f"Written to {output_path}")
