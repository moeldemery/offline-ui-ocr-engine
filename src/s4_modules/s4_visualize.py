"""S4 visualization: overlay boxes and captions on the original image."""

from pathlib import Path
import cv2

from .s4_config import PALETTE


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
