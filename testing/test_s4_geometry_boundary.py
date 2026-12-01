import cv2
import numpy as np

from src.s4_modules.s4_geometry import detect_geometry_candidates


def test_screenshot_boundary_preserves_contained_widget_not_glyph_candidate():
    border_img = np.zeros((120, 240), dtype=np.uint8)
    cv2.rectangle(border_img, (60, 45), (78, 63), 255, 2)
    cv2.rectangle(border_img, (160, 45), (178, 63), 255, 2)

    screenshot = np.full((120, 240), 240, dtype=np.uint8)
    cv2.rectangle(screenshot, (60, 45), (78, 63), 0, 2)

    candidates = detect_geometry_candidates(
        border_img,
        screenshot_img=screenshot,
        text_height=14,
        ocr_items=[
            {"bbox": [59, 43, 110, 24], "text": "Toggle label"},
            {"bbox": [159, 43, 50, 24], "text": "glyph"},
        ],
    )

    assert any(candidate["bbox"][0] < 100 for candidate in candidates)
    assert not any(candidate["bbox"][0] > 140 for candidate in candidates)
