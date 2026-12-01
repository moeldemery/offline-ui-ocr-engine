import cv2
import numpy as np

from src.s4_modules.s4_classify import run_geometry_and_classify


def _draw_rounded_square(image, start, end, radius, thickness=2):
    x1, y1 = start
    x2, y2 = end
    cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), 255, thickness)
    cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), 255, thickness)
    cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), 255, thickness)
    cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), 255, thickness)
    arcs = [
        ((x1 + radius, y1 + radius), 180),
        ((x2 - radius, y1 + radius), 270),
        ((x2 - radius, y2 - radius), 0),
        ((x1 + radius, y2 - radius), 90),
    ]
    for center, start_angle in arcs:
        cv2.ellipse(
            image,
            center,
            (radius, radius),
            0,
            start_angle,
            start_angle + 90,
            255,
            thickness,
        )


def _classify_toggle(border):
    result = run_geometry_and_classify(
        np.full((*border.shape, 3), 240, dtype=np.uint8),
        border,
        raw_ocr_items=[{"bbox": [75, 47, 80, 16], "text": "Option", "confidence": 0.9}],
        detected_theme="light",
        text_height=14,
    )
    return next(
        element["type"]
        for element in result["elements"]
        if element["type"] in ("checkbox", "radio")
    )


def test_rounded_square_is_checkbox_while_circle_is_radio():
    rounded_square = np.zeros((120, 180), dtype=np.uint8)
    _draw_rounded_square(rounded_square, (50, 45), (70, 65), radius=7)
    circle = np.zeros((120, 180), dtype=np.uint8)
    cv2.circle(circle, (60, 55), 10, 255, 2)

    assert _classify_toggle(rounded_square) == "checkbox"
    assert _classify_toggle(circle) == "radio"
