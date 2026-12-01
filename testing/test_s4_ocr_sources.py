import numpy as np
import pytest

from src.s4_modules.s4_classify import run_geometry_and_classify


@pytest.mark.parametrize(
    ("raw_items", "rejected"),
    [
        ([], 0),
        ([{"bbox": [2, 2, 20, 10], "text": ""}], 1),
    ],
)
def test_classifier_falls_back_to_first_source_with_valid_ocr(raw_items, rejected):
    result = run_geometry_and_classify(
        np.full((60, 120, 3), 240, dtype=np.uint8),
        np.zeros((60, 120), dtype=np.uint8),
        raw_ocr_items=raw_items,
        phrase_items=[{"bbox": [10, 20, 80, 14], "text": "Phrase fallback"}],
        initial_labels=[{"bbox": [10, 20, 80, 14], "text": "Initial label"}],
        detected_theme="light",
        text_height=14,
    )

    assert result["diagnostics"]["ocr_source"] == "phrase_items"
    assert result["diagnostics"]["invalid_or_duplicate_ocr"] == rejected
    assert [element["text"] for element in result["elements"]] == ["Phrase fallback"]
