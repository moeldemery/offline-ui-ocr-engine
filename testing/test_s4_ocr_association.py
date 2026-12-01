import cv2
import numpy as np

from src.s4_modules.s4_classify import run_geometry_and_classify


def test_checked_toggle_ocr_span_associates_with_checkbox():
    border = np.zeros((120, 240), dtype=np.uint8)
    cv2.rectangle(border, (50, 45), (66, 61), 255, 2)
    ocr_items = [
        {
            "bbox": [60, 45, 130, 16],
            "text": "✓Wound care required",
            "confidence": 0.95,
        }
    ]

    result = run_geometry_and_classify(
        np.full((120, 240, 3), 240, dtype=np.uint8),
        border,
        raw_ocr_items=ocr_items,
        detected_theme="light",
        text_height=14,
    )

    checkboxes = [element for element in result["elements"] if element["type"] == "checkbox"]
    assert len(checkboxes) == 1
    assert checkboxes[0]["label"] == "✓Wound care required"
    assert checkboxes[0]["text"] == ""
