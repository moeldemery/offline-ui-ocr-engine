"""S4 visualization: overlay boxes and captions on the original image."""

from pathlib import Path
import cv2
import numpy as np

from .s4_config import PALETTE


def _draw_dashed_rect(img, pt1, pt2, color, thickness=1, dash_length=8, gap_length=4):
    """Draw a dashed rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    # Top edge
    for x in range(x1, x2, dash_length + gap_length):
        x_end = min(x + dash_length, x2)
        cv2.line(img, (x, y1), (x_end, y1), color, thickness)
    # Bottom edge
    for x in range(x1, x2, dash_length + gap_length):
        x_end = min(x + dash_length, x2)
        cv2.line(img, (x, y2), (x_end, y2), color, thickness)
    # Left edge
    for y in range(y1, y2, dash_length + gap_length):
        y_end = min(y + dash_length, y2)
        cv2.line(img, (x1, y), (x1, y_end), color, thickness)
    # Right edge
    for y in range(y1, y2, dash_length + gap_length):
        y_end = min(y + dash_length, y2)
        cv2.line(img, (x2, y), (x2, y_end), color, thickness)


def save_classified_visualization(bgr_img, elements, output_path):
    vis = bgr_img.copy()
    for el in elements:
        bbox = el.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        elem_type = el.get("type", "unknown")
        color = PALETTE.get(elem_type, (200, 200, 200))
        thickness = 1 if elem_type in ("panel", "group_box") else 2

        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)

        # Draw table cells with dashed rectangles if table evidence exists
        if elem_type == "table":
            evidence = el.get("classification_evidence", {})
            table_info = evidence.get("table", {})
            row_ys_est = table_info.get("row_ys_est", [])
            col_xs_est = table_info.get("col_xs_est", [])
            cell_color = PALETTE.get("table_cell", (100, 200, 255))

            if row_ys_est and col_xs_est:
                # Draw cell grid
                for ry in row_ys_est:
                    for cx in col_xs_est:
                        # Create a cell around the intersection
                        cell_w = int(w / max(1, len(col_xs_est)))
                        cell_h = int(h / max(1, len(row_ys_est)))
                        cell_x = x + int(cx - x) - cell_w // 2
                        cell_y = y + int(ry - y) - cell_h // 2
                        # Clamp to table bounds
                        cell_x = max(x, min(cell_x, x + w - cell_w))
                        cell_y = max(y, min(cell_y, y + h - cell_h))
                        if cell_w > 5 and cell_h > 5:
                            _draw_dashed_rect(
                                vis,
                                (cell_x, cell_y),
                                (cell_x + cell_w, cell_y + cell_h),
                                cell_color,
                                thickness=1,
                                dash_length=6,
                                gap_length=3,
                            )

        caption = elem_type
        if el.get("label"):
            caption = "{}: {}".format(elem_type, str(el["label"])[:24])
        elif el.get("text"):
            caption = "{} [{}]".format(elem_type, str(el["text"])[:20])

        text_y = max(12, y - 4) if y >= 16 else min(vis.shape[0] - 4, y + h + 12)
        cv2.putText(
            vis,
            caption,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(output_path), vis)
    return Path(output_path)
