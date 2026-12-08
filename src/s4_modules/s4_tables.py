
#####################
"""S4 Table Detection: orchestration + post-processing.

- Runs L0 heuristic detection (see s4_tables_l0)
- If line masks are available, runs L1 grid refinement (see s4_tables_l1)
- Provides suppress_internal_candidates() for removing candidates inside
  confirmed table row-bands
"""

from .s4_tables_L0 import detect_tables_L0
from .s4_tables_L1 import refine_tables_with_grid, detect_table_grid


def detect_tables(candidates, phrases, H, cfg, h_mask=None, v_mask=None,
                  ocr_items=None, titles=None):
    """Run L0 then optionally L1.

    Signature change: `gray` parameter removed (was unused).
    Callers depending on the old signature must drop the `gray` argument.

    Returns table dicts; those with was_l0_only=True and empty row_ys_est
    will be reclassified as panel/group_box by the classification stage.
    """
    tables = detect_tables_L0(candidates, phrases, H, cfg, titles=titles)
    if h_mask is not None and v_mask is not None and ocr_items is not None:
        tables = refine_tables_with_grid(tables, h_mask, v_mask, ocr_items, H, cfg)
    return tables


def suppress_internal_candidates(candidates, tables, H, cfg):
    """Remove candidates that sit inside a single confirmed table row-band.

    Only tables with populated row_ys_est (i.e. L1 grid succeeded) trigger
    suppression. L0-only tables are reclassified as panels by the
    classification stage — their interior candidates MUST be preserved.
    """
    if not tables:
        return candidates

    suppress_max_area = (2 * H) ** 2
    kept = []

    for c in candidates:
        cx, cy_c, cw, ch = c["bbox"]
        c_area = cw * ch
        c_center_y = cy_c + ch / 2
        c_center_x = cx + cw / 2
        in_single_band = False

        for table in tables:
            # Skip unconfirmed tables (no grid → will be reclassified as panel)
            row_ys = table.get("row_ys_est", [])
            if len(row_ys) < 2:
                continue
            tx, ty, tw, th = table["bbox"]
            if not (tx <= c_center_x <= tx + tw and ty <= c_center_y <= ty + th):
                continue
            for i in range(len(row_ys) - 1):
                if row_ys[i] <= cy_c and cy_c + ch <= row_ys[i + 1]:
                    in_single_band = True
                    break
            if in_single_band:
                break

        if in_single_band and c_area < suppress_max_area:
            continue  # suppress
        kept.append(c)

    return kept