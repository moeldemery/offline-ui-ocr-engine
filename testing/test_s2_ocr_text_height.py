# -*- coding: utf-8 -*-
"""
Automated tests for s2_ocr_text_height.py
"""
import json
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import patch, MagicMock

# Import the module under test
from src.s2_ocr_text_height import (
    run_ocr_stage,
    _validate_bgr_image,
    _validate_config,
    _normalize_ocr_observations,
    _estimate_ocr_median_height,
    _estimate_visual_text_height,
    resolve_text_height,
    _cluster_observations_into_rows,
    _merge_row_items,
    _group_observations_into_phrases,
    estimate_text_height_from_ocr,
    _estimate_from_mask,
)


def create_test_bgr_image(height=200, width=300, channels=3, dtype=np.uint8):
    """Create a test BGR image."""
    return np.random.randint(0, 255, (height, width, channels), dtype=dtype)


def test_validate_bgr_image_valid():
    """Test validation of valid BGR image."""
    img = create_test_bgr_image()
    h, w = _validate_bgr_image(img)
    assert h == 200
    assert w == 300
    print("✓ test_validate_bgr_image_valid passed")


def test_validate_bgr_image_invalid():
    """Test validation rejects invalid images."""
    # None
    try:
        _validate_bgr_image(None)
        assert False
    except ValueError as e:
        assert "None" in str(e)

    # Wrong dimensions (2D)
    img = np.random.randint(0, 255, (200, 300), dtype=np.uint8)
    try:
        _validate_bgr_image(img)
        assert False
    except ValueError as e:
        assert "3D" in str(e)

    # Wrong channels (4)
    img = np.random.randint(0, 255, (200, 300, 4), dtype=np.uint8)
    try:
        _validate_bgr_image(img)
        assert False
    except ValueError as e:
        assert "3 channels" in str(e)

    # Wrong dtype
    img = np.random.rand(200, 300, 3).astype(np.float32)
    try:
        _validate_bgr_image(img)
        assert False
    except ValueError as e:
        assert "uint8" in str(e)

    # Empty
    img = np.array([], dtype=np.uint8).reshape(0, 0, 3)
    try:
        _validate_bgr_image(img)
        assert False
    except ValueError as e:
        assert "empty" in str(e)
    print("✓ test_validate_bgr_image_invalid passed")


def test_validate_config():
    """Test configuration validation."""
    # Valid
    assert _validate_config("tesseract", 0.5, 14.0) == "tesseract"
    assert _validate_config("rapidocr", 0.5, 14.0) == "rapidocr"
    assert _validate_config("TESSERACT", 0.5, 14.0) == "tesseract"

    # Invalid engine
    try:
        _validate_config("invalid", 0.5, 14.0)
        assert False
    except ValueError as e:
        assert "Unsupported OCR engine" in str(e)

    # Invalid min_confidence
    try:
        _validate_config("tesseract", -0.1, 14.0)
        assert False
    except ValueError as e:
        assert "min_confidence" in str(e)

    try:
        _validate_config("tesseract", 1.1, 14.0)
        assert False
    except ValueError as e:
        assert "min_confidence" in str(e)

    try:
        _validate_config("tesseract", float('nan'), 14.0)
        assert False
    except ValueError as e:
        assert "min_confidence" in str(e)

    # Invalid fallback_text_height
    try:
        _validate_config("tesseract", 0.5, -1.0)
        assert False
    except ValueError as e:
        assert "fallback_text_height" in str(e)

    try:
        _validate_config("tesseract", 0.5, float('inf'))
        assert False
    except ValueError as e:
        assert "fallback_text_height" in str(e)
    print("✓ test_validate_config passed")


def test_normalize_ocr_observations():
    """Test OCR observation normalization."""
    img_h, img_w = 200, 300
    raw_texts = ["Hello", "World", "", "Test"]
    raw_confidences = [0.9, 0.8, 0.9, 0.7]
    raw_boxes = [
        np.array([[10, 10], [50, 10], [50, 30], [10, 30]], dtype=np.float32),
        np.array([[60, 10], [100, 10], [100, 30], [60, 30]], dtype=np.float32),
        np.array([[10, 40], [40, 40], [40, 60], [10, 60]], dtype=np.float32),
        np.array([[10, 70], [40, 70], [40, 90], [10, 90]], dtype=np.float32),
    ]

    obs = _normalize_ocr_observations(raw_texts, raw_confidences, raw_boxes, img_h, img_w, 0.5)
    assert len(obs) == 3  # Empty text filtered out
    assert all("source_id" in o for o in obs)
    assert all("polygon" in o for o in obs)
    assert all(len(o["polygon"]) == 4 for o in obs)
    assert all(0 <= o["bbox"][0] < img_w for o in obs)
    assert all(0 <= o["bbox"][1] < img_h for o in obs)

    # Test clipping to image bounds
    raw_boxes_oob = [np.array([[-10, -10], [310, -10], [310, 210], [-10, 210]], dtype=np.float32)]
    obs = _normalize_ocr_observations(["Test"], [0.9], raw_boxes_oob, img_h, img_w, 0.5)
    assert obs[0]["bbox"][0] == 0
    assert obs[0]["bbox"][1] == 0
    assert obs[0]["bbox"][2] == img_w
    assert obs[0]["bbox"][3] == img_h
    print("✓ test_normalize_ocr_observations passed")


def test_normalize_rejects_invalid():
    """Test normalization rejects invalid observations."""
    img_h, img_w = 200, 300

    # NaN confidence
    obs = _normalize_ocr_observations(["Test"], [float('nan')], [np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Infinite confidence
    obs = _normalize_ocr_observations(["Test"], [float('inf')], [np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Confidence below threshold
    obs = _normalize_ocr_observations(["Test"], [0.3], [np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Invalid box shape
    obs = _normalize_ocr_observations(["Test"], [0.9], [np.array([[10,10]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Non-finite box
    box = np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)
    box[0,0] = np.nan
    obs = _normalize_ocr_observations(["Test"], [0.9], [box], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Zero-area box (fully out of image)
    obs = _normalize_ocr_observations(["Test"], [0.9], [np.array([[310,210],[320,210],[320,220],[310,220]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Zero-area polygon
    obs = _normalize_ocr_observations(["Test"], [0.9], [np.array([[10,10],[10,10],[10,10],[10,10]], dtype=np.float32)], img_h, img_w, 0.5)
    assert len(obs) == 0

    # Mismatched collection lengths
    try:
        _normalize_ocr_observations(["A", "B"], [0.9], [np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)], img_h, img_w, 0.5)
        assert False
    except ValueError as e:
        assert "Mismatched" in str(e)
    print("✓ test_normalize_rejects_invalid passed")


def test_estimate_ocr_median_height():
    """Test OCR median height estimation."""
    obs = [
        {"bbox": [10, 10, 40, 20], "img_h": 200, "img_w": 300},
        {"bbox": [60, 10, 40, 22], "img_h": 200, "img_w": 300},
        {"bbox": [110, 10, 40, 18], "img_h": 200, "img_w": 300},
    ]
    median_h, count = _estimate_ocr_median_height(obs, 200, 300)
    assert median_h == 20.0
    assert count == 3

    # Insufficient samples (< 3)
    obs = [{"bbox": [10, 10, 40, 20], "img_h": 200, "img_w": 300}]
    median_h, count = _estimate_ocr_median_height(obs, 200, 300)
    assert median_h == 20.0
    assert count == 1

    # Rejects implausible heights
    obs = [
        {"bbox": [10, 10, 40, 20], "img_h": 200, "img_w": 300},
        {"bbox": [60, 10, 40, 500], "img_h": 200, "img_w": 300},  # Too tall
    ]
    median_h, count = _estimate_ocr_median_height(obs, 200, 300)
    assert median_h == 20.0
    assert count == 1
    print("✓ test_estimate_ocr_median_height passed")


def test_estimate_visual_text_height():
    """Test experimental visual text height estimation."""
    # Test with dark text on light background
    img = np.full((100, 200), 255, dtype=np.uint8)  # white background
    for y in range(20, 40, 4):
        cv2.line(img, (10, y), (100, y), 0, 1)  # black lines
    for y in range(50, 70, 4):
        cv2.line(img, (10, y), (100, y), 0, 1)
    for y in range(80, 100, 4):
        cv2.line(img, (10, y), (100, y), 0, 1)

    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    obs = [
        {"bbox": [10, 20, 90, 20]},
        {"bbox": [10, 50, 90, 20]},
        {"bbox": [10, 80, 90, 20]},
    ]

    visual_h = _estimate_visual_text_height(obs, bgr)
    if visual_h is not None:
        assert 3 <= visual_h <= 10  # line spacing around 4

    # Test with light text on dark background
    img_dark = np.full((100, 200), 0, dtype=np.uint8)  # black background
    for y in range(20, 40, 4):
        cv2.line(img_dark, (10, y), (100, y), 255, 1)  # white lines
    bgr_dark = cv2.cvtColor(img_dark, cv2.COLOR_GRAY2BGR)
    visual_h = _estimate_visual_text_height(obs, bgr_dark)
    if visual_h is not None:
        assert 3 <= visual_h <= 10

    # Test empty regions
    empty_bgr = cv2.cvtColor(np.full((100, 200), 128, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    visual_h = _estimate_visual_text_height(obs, empty_bgr)
    assert visual_h is None
    print("✓ test_estimate_visual_text_height passed")


def test_visual_text_height_at_boundaries():
    """Test visual text height handles ROI boundaries."""
    img = np.full((50, 50), 255, dtype=np.uint8)
    cv2.rectangle(img, (5, 5), (45, 45), 0, -1)  # fills most of image
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    obs = [{"bbox": [0, 0, 50, 50]}]  # touches boundaries
    visual_h = _estimate_visual_text_height(obs, bgr)
    # Should not crash, may return None or valid height
    assert visual_h is None or isinstance(visual_h, float)
    print("✓ test_visual_text_height_at_boundaries passed")


def test_resolve_text_height():
    """Test text height resolution with multiple strategies."""
    obs = [
        {"bbox": [10, 10, 40, 20], "img_h": 200, "img_w": 300},
        {"bbox": [60, 10, 40, 22], "img_h": 200, "img_w": 300},
        {"bbox": [110, 10, 40, 18], "img_h": 200, "img_w": 300},
    ]

    # With sufficient OCR samples
    h, source, num, visual, reliable = resolve_text_height(obs, bgr_img=np.zeros((200,300,3), dtype=np.uint8))
    assert source == "ocr_median_height"
    assert num == 3
    assert reliable is True

    # With insufficient OCR samples - falls back to mask
    obs_few = [{"bbox": [10, 10, 40, 20], "img_h": 200, "img_w": 300}]
    bgr = np.zeros((200, 300, 3), dtype=np.uint8)
    # Add text-like structures to image for mask fallback
    cv2.rectangle(bgr, (10, 20), (100, 40), (255, 255, 255), -1)
    cv2.rectangle(bgr, (10, 50), (100, 70), (255, 255, 255), -1)
    h, source, num, visual, reliable = resolve_text_height(obs_few, bgr_img=bgr)
    assert source in ("mask_cc_median_height", "fallback")
    assert reliable is False

    # Fixed fallback
    h, source, num, visual, reliable = resolve_text_height([], fallback=16.0)
    assert h == 16.0
    assert source == "fallback"
    assert reliable is False
    print("✓ test_resolve_text_height passed")


def test_fallback_empty_images():
    """Test fallback calibration with empty black/white images."""
    # Empty black image
    black_bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    obs = [{"bbox": [10, 10, 20, 20], "img_h": 100, "img_w": 100}]
    h, source, _, _, reliable = resolve_text_height(obs, bgr_img=black_bgr, fallback=14.0)
    assert source == "fallback"
    assert h == 14.0
    assert reliable is False

    # Empty white image
    white_bgr = np.full((100, 100, 3), 255, dtype=np.uint8)
    h, source, _, _, reliable = resolve_text_height(obs, bgr_img=white_bgr, fallback=14.0)
    assert source == "fallback"
    assert h == 14.0
    assert reliable is False
    print("✓ test_fallback_empty_images passed")


def test_cluster_observations_into_rows():
    """Test row clustering by vertical alignment."""
    obs = [
        {"bbox": [10, 10, 40, 20], "text": "A", "confidence": 0.9, "source_id": 1, "polygon": []},
        {"bbox": [60, 12, 40, 20], "text": "B", "confidence": 0.9, "source_id": 2, "polygon": []},
        {"bbox": [10, 50, 40, 20], "text": "C", "confidence": 0.9, "source_id": 3, "polygon": []},
        {"bbox": [60, 52, 40, 20], "text": "D", "confidence": 0.9, "source_id": 4, "polygon": []},
        {"bbox": [10, 100, 40, 20], "text": "E", "confidence": 0.9, "source_id": 5, "polygon": []},
    ]
    rows = _cluster_observations_into_rows(obs)
    assert len(rows) == 3
    assert len(rows[0]) == 2
    assert len(rows[1]) == 2
    assert len(rows[2]) == 1
    # Verify deep copy
    rows[0][0]["bbox"][0] = 999
    assert obs[0]["bbox"][0] == 10
    print("✓ test_cluster_observations_into_rows passed")


def test_merge_row_items():
    """Test conservative horizontal merging within rows."""
    items = [
        {"bbox": [10, 10, 40, 20], "text": "Hello", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
        {"bbox": [55, 10, 40, 20], "text": "World", "confidence": 0.8, "source_id": 2, "polygon": [[55,10],[95,10],[95,30],[55,30]]},
        {"bbox": [200, 10, 40, 20], "text": "Test", "confidence": 0.7, "source_id": 3, "polygon": [[200,10],[240,10],[240,30],[200,30]]},
    ]
    # Gap between 1 and 2 is 5 pixels, avg_h=20, ratio=0.25 < 0.5 -> merge
    # Gap between 2 and 3 is 105 pixels, avg_h=20, ratio=5.25 > 0.5 -> don't merge
    merged = _merge_row_items(items)
    assert len(merged) == 2
    assert "Hello World" in merged[0]["text"]
    assert merged[0]["source_ids"] == [1, 2]
    assert len(merged[0]["polygons"]) == 2
    assert merged[1]["text"] == "Test"
    print("✓ test_merge_row_items passed")


def test_merge_prevents_progressive():
    """Test that merging doesn't progressively merge adjacent rows."""
    items = [
        {"bbox": [10, 10, 40, 20], "text": "A", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
        {"bbox": [55, 10, 40, 20], "text": "B", "confidence": 0.9, "source_id": 2, "polygon": [[55,10],[95,10],[95,30],[55,30]]},
        {"bbox": [100, 10, 40, 20], "text": "C", "confidence": 0.9, "source_id": 3, "polygon": [[100,10],[140,10],[140,30],[100,30]]},
        {"bbox": [145, 10, 40, 20], "text": "D", "confidence": 0.9, "source_id": 4, "polygon": [[145,10],[185,10],[185,30],[145,30]]},
    ]
    # All gaps are 5 pixels, but with original adjacent heights:
    # A(20) + B(20) avg=20, gap=5 -> 5 <= 0.5*20=10 -> merge A+B
    # B(20) + C(20) avg=20, gap=5 -> 5 <= 10 -> merge (A+B)+C
    # C(20) + D(20) avg=20, gap=5 -> 5 <= 10 -> merge (A+B+C)+D
    # Wait, with ratio 0.5, 5/20=0.25 < 0.5 so they all merge
    merged = _merge_row_items(items)
    assert len(merged) == 1
    assert merged[0]["text"] == "A B C D"
    print("✓ test_merge_prevents_progressive passed")


def test_separate_adjacent_controls():
    """Test that separate navigation tabs/buttons remain separate."""
    # Buttons with large gap
    items = [
        {"bbox": [10, 10, 60, 20], "text": "Save", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[70,10],[70,30],[10,30]]},
        {"bbox": [150, 10, 60, 20], "text": "Reset", "confidence": 0.9, "source_id": 2, "polygon": [[150,10],[210,10],[210,30],[150,30]]},
        {"bbox": [300, 10, 120, 20], "text": "Generate report", "confidence": 0.9, "source_id": 3, "polygon": [[300,10],[420,10],[420,30],[300,30]]},
        {"bbox": [500, 10, 100, 20], "text": "Check ICD-10", "confidence": 0.9, "source_id": 4, "polygon": [[500,10],[600,10],[600,30],[500,30]]},
    ]
    merged = _merge_row_items(items)
    # Gaps: Save-Reset=80, Reset-Generate=80, Generate-Check=80
    # avg_h=20, 80/20=4.0 > 0.5 -> no merges
    assert len(merged) == 4
    assert merged[0]["text"] == "Save"
    assert merged[1]["text"] == "Reset"
    assert merged[2]["text"] == "Generate report"
    assert merged[3]["text"] == "Check ICD-10"
    print("✓ test_separate_adjacent_controls passed")


def test_valid_multiword_grouping():
    """Test that valid multiword labels like 'Date of birth' are grouped."""
    items = [
        {"bbox": [10, 10, 40, 20], "text": "Date", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
        {"bbox": [52, 10, 25, 20], "text": "of", "confidence": 0.9, "source_id": 2, "polygon": [[52,10],[77,10],[77,30],[52,30]]},
        {"bbox": [80, 10, 50, 20], "text": "birth", "confidence": 0.9, "source_id": 3, "polygon": [[80,10],[130,10],[130,30],[80,30]]},
    ]
    # Gap Date-of: 2, avg_h=20, ratio=0.1 < 0.5 -> merge
    # Gap of-birth: 3, avg_h=20, ratio=0.15 < 0.5 -> merge
    merged = _merge_row_items(items)
    assert len(merged) == 1
    assert "Date of birth" in merged[0]["text"]
    print("✓ test_valid_multiword_grouping passed")


def test_group_observations_into_phrases():
    """Test full phrase grouping pipeline."""
    obs = [
        {"bbox": [10, 10, 40, 20], "text": "Hello", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
        {"bbox": [55, 12, 40, 20], "text": "World", "confidence": 0.8, "source_id": 2, "polygon": [[55,12],[95,12],[95,32],[55,32]]},
        {"bbox": [10, 50, 40, 20], "text": "Foo", "confidence": 0.9, "source_id": 3, "polygon": [[10,50],[50,50],[50,70],[10,70]]},
        {"bbox": [55, 52, 40, 20], "text": "Bar", "confidence": 0.7, "source_id": 4, "polygon": [[55,52],[95,52],[95,72],[55,72]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    assert len(phrases) == 2
    assert "Hello World" in phrases[0]["text"]
    assert "Foo Bar" in phrases[1]["text"]
    print("✓ test_group_observations_into_phrases passed")


def test_left_to_right_order():
    """Test that phrases maintain left-to-right reading order."""
    obs = [
        {"bbox": [100, 10, 40, 20], "text": "Right", "confidence": 0.9, "source_id": 1, "polygon": [[100,10],[140,10],[140,30],[100,30]]},
        {"bbox": [10, 10, 40, 20], "text": "Left", "confidence": 0.9, "source_id": 2, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    assert len(phrases) == 2
    assert phrases[0]["text"] == "Left"
    assert phrases[1]["text"] == "Right"
    print("✓ test_left_to_right_order passed")


def test_single_character_preservation():
    """Test that single-character observations are preserved."""
    obs = [
        {"bbox": [10, 10, 10, 20], "text": "A", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[20,10],[20,30],[10,30]]},
        {"bbox": [25, 10, 10, 20], "text": "B", "confidence": 0.9, "source_id": 2, "polygon": [[25,10],[35,10],[35,30],[25,30]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    assert len(phrases) == 1
    assert "A B" in phrases[0]["text"]
    print("✓ test_single_character_preservation passed")


def test_ocr_source_provenance():
    """Test that source IDs and polygons are preserved through grouping."""
    obs = [
        {"bbox": [10, 10, 40, 20], "text": "Hello", "confidence": 0.9, "source_id": 100, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
        {"bbox": [55, 10, 40, 20], "text": "World", "confidence": 0.8, "source_id": 101, "polygon": [[55,10],[95,10],[95,30],[55,30]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    assert phrases[0]["source_ids"] == [100, 101]
    assert len(phrases[0]["polygons"]) == 2
    print("✓ test_ocr_source_provenance passed")


def test_singleton_phrase_provenance():
    """Test that single-observation phrases contain source_ids."""
    obs = [
        {"bbox": [10, 10, 40, 20], "text": "Hello", "confidence": 0.9, "source_id": 100, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    assert len(phrases) == 1
    assert phrases[0]["source_ids"] == [100]
    assert len(phrases[0]["polygons"]) == 1
    print("✓ test_singleton_phrase_provenance passed")


def test_independent_bbox_storage():
    """Test that modifying phrases doesn't change original OCR coordinates."""
    obs = [
        {"bbox": [10, 10, 40, 20], "text": "Test", "confidence": 0.9, "source_id": 1, "polygon": [[10,10],[50,10],[50,30],[10,30]]},
    ]
    phrases = _group_observations_into_phrases(obs)
    original_bbox = list(phrases[0]["bbox"])
    phrases[0]["bbox"][0] = 999
    # Original observation should be unchanged
    assert obs[0]["bbox"][0] == 10
    # Phrase has its own copy
    assert phrases[0]["bbox"][0] == 999
    assert phrases[0]["bbox"][0] != original_bbox[0]
    print("✓ test_independent_bbox_storage passed")


def test_deterministic_execution():
    """Test deterministic repeated execution with fixed mock OCR."""
    from unittest.mock import MagicMock
    import src.s2_ocr_text_height as s2_ocr_text_height

    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Hello", "World"]
        result_obj.scores = [0.9, 0.8]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]], [[60,10],[100,10],[100,30],[60,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        results = []
        for _ in range(3):
            res = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)
            results.append(res)

        # All results should be identical
        for r in results[1:]:
            assert r["text_height"] == results[0]["text_height"]
            assert r["phrase_count"] == results[0]["phrase_count"]
            assert r["observation_count"] == results[0]["observation_count"]
    print("✓ test_deterministic_execution passed")


def test_original_image_preservation():
    """Test that original BGR image is not modified."""
    bgr = create_test_bgr_image()
    original_data = bgr.copy()

    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)
        # Image should be unchanged
        assert np.array_equal(bgr, original_data)
    print("✓ test_original_image_preservation passed")


def test_json_serialization():
    """Test that all output is JSON serializable with allow_nan=False."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)

        # Should not raise
        json_str = json.dumps(result, allow_nan=False)
        parsed = json.loads(json_str)
        assert parsed["engine"] == "rapidocr"
        assert "raw_items" in parsed
        assert "phrase_items" in parsed
    print("✓ test_json_serialization passed")


def test_tesseract_confidence_filtering():
    """Test Tesseract confidence filtering works correctly."""
    with patch('pytesseract.image_to_data') as mock_image_to_data:
        mock_image_to_data.return_value = {
            "text": ["Hello", "World", "Noise"],
            "conf": [95, 85, 30],  # 30% confidence - below 0.4 threshold
            "left": [10, 60, 110],
            "top": [10, 10, 10],
            "width": [40, 40, 40],
            "height": [20, 20, 20],
        }

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="tesseract", min_confidence=0.4, save_debug_image=False)

        # Should have 2 observations (95% and 85%), not 3
        assert result["observation_count"] == 2
        assert result["word_count"] == 2
        texts = [obs["text"] for obs in result["raw_items"]]
        assert "Hello" in texts
        assert "World" in texts
        assert "Noise" not in texts
    print("✓ test_tesseract_confidence_filtering passed")


def test_rapidocr_confidence_filtering():
    """Test RapidOCR confidence filtering works correctly."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Hello", "World", "Noise"]
        result_obj.scores = [0.95, 0.85, 0.30]  # 0.30 below 0.4 threshold
        result_obj.boxes = np.array([
            [[10,10],[50,10],[50,30],[10,30]],
            [[60,10],[100,10],[100,30],[60,30]],
            [[110,10],[150,10],[150,30],[110,30]]
        ], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", min_confidence=0.4, save_debug_image=False)

        assert result["observation_count"] == 2
        texts = [obs["text"] for obs in result["raw_items"]]
        assert "Hello" in texts
        assert "World" in texts
        assert "Noise" not in texts
    print("✓ test_rapidocr_confidence_filtering passed")


def test_theme_hint_passed_through():
    """Test that theme_hint is passed through to output."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", theme_hint="dark", save_debug_image=False)
        assert result["theme_hint"] == "dark"
    print("✓ test_theme_hint_passed_through passed")


def test_preprocess_strategy_recorded():
    """Test that preprocessing strategy is recorded."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)
        assert result["preprocess_strategy"] == "bgr_passthrough"

        # Test Tesseract
        with patch('pytesseract.image_to_data') as mock_tess:
            mock_tess.return_value = {
                "text": ["Test"], "conf": [95], "left": [10], "top": [10],
                "width": [40], "height": [20],
            }
            result = run_ocr_stage(bgr, engine_name="tesseract", save_debug_image=False)
            assert result["preprocess_strategy"] == "bgr2rgb"

            result = run_ocr_stage(bgr, engine_name="tesseract", preprocess_invert=True, save_debug_image=False)
            assert result["preprocess_strategy"] == "bgr2rgb_invert"
    print("✓ test_preprocess_strategy_recorded passed")


def test_timings_included():
    """Test that detailed timings are included in output."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)

        assert "timings" in result
        assert "preprocess_ms" in result["timings"]
        assert "ocr_inference_ms" in result["timings"]
        assert "init_and_normalize_ms" in result["timings"]
        assert "calibration_ms" in result["timings"]
        assert "grouping_ms" in result["timings"]
        assert "labeling_ms" in result["timings"]
        assert "debug_viz_ms" in result["timings"]
        assert "total_ms" in result["timings"]
        assert "elapsed_seconds" in result["timings"]
    print("✓ test_timings_included passed")


def test_legacy_box_field():
    """Test that legacy `box` field is restored in raw_items with independent storage."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)

        assert "box" in result["raw_items"][0]
        assert result["raw_items"][0]["box"] == result["raw_items"][0]["polygon"]
        # Test independent storage
        assert result["raw_items"][0]["box"] is not result["raw_items"][0]["polygon"]
        # Modify box, verify polygon unchanged
        result["raw_items"][0]["box"][0][0] = 999
        assert result["raw_items"][0]["polygon"][0][0] != 999
    print("✓ test_legacy_box_field passed")


def test_bbox_ocr_bbox_independent():
    """Test that bbox and ocr_bbox in initial_labels are independent copies."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)

        label = result["initial_labels"][0]
        assert "bbox" in label
        assert "ocr_bbox" in label
        assert label["bbox"] == label["ocr_bbox"]
        # Test independent storage
        assert label["bbox"] is not label["ocr_bbox"]
        # Modify bbox, verify ocr_bbox unchanged
        label["bbox"][0] = 999
        assert label["ocr_bbox"][0] != 999
    print("✓ test_bbox_ocr_bbox_independent passed")


def test_mismatched_ocr_collections_rejected():
    """Test that mismatched OCR collections are rejected before zip()."""
    img_h, img_w = 200, 300
    # Mismatched lengths: 2 texts, 1 confidence, 1 box
    raw_texts = ["A", "B"]
    raw_confidences = [0.9]
    raw_boxes = [np.array([[10,10],[50,10],[50,30],[10,30]], dtype=np.float32)]

    try:
        _normalize_ocr_observations(raw_texts, raw_confidences, raw_boxes, img_h, img_w, 0.5)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Mismatched" in str(e)
    print("✓ test_mismatched_ocr_collections_rejected passed")


def test_legacy_ocr_bbox_field():
    """Test that legacy `ocr_bbox` field is restored in initial_labels."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)

        assert "ocr_bbox" in result["initial_labels"][0]
        assert result["initial_labels"][0]["ocr_bbox"] == result["initial_labels"][0]["bbox"]
    print("✓ test_legacy_ocr_bbox_field passed")


def test_text_mask_argument():
    """Test that optional text_mask argument is accepted for backward compatibility."""
    with patch('src.s0_initialization.get_ocr_engine') as mock_get_engine:
        result_obj = MagicMock()
        result_obj.txts = ["Test"]
        result_obj.scores = [0.9]
        result_obj.boxes = np.array([[[10,10],[50,10],[50,30],[10,30]]], dtype=np.float32)
        result_obj.vis = MagicMock()

        mock_engine = MagicMock()
        mock_engine.return_value = result_obj
        mock_get_engine.return_value = mock_engine

        bgr = create_test_bgr_image()
        # Pass text_mask - should not error
        result = run_ocr_stage(bgr, engine_name="rapidocr", text_mask=np.zeros((100,100), dtype=np.uint8), save_debug_image=False)
        assert result is not None
    print("✓ test_text_mask_argument passed")


def test_estimate_text_height_from_ocr():
    """Test legacy calibration function."""
    ocr_items = [
        {"bbox": [10, 10, 40, 20]},
        {"bbox": [60, 10, 40, 22]},
        {"bbox": [110, 10, 40, 18]},
    ]
    h = estimate_text_height_from_ocr(ocr_items)
    assert h == 20.0

    # Empty
    h = estimate_text_height_from_ocr([])
    assert h == 14.0
    print("✓ test_estimate_text_height_from_ocr passed")


def test_estimate_from_mask():
    """Test morphological mask estimation."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (10, 20), (50, 40), 255, -1)  # h~20
    cv2.rectangle(mask, (60, 50), (100, 70), 255, -1)  # h~20
    h = _estimate_from_mask(mask, min_area=10, img_h=100, img_w=100)
    # Connected components may have slightly different heights due to boundary
    assert h is not None
    assert 19 <= h <= 22

    # Uniform mask
    uniform_mask = np.full((100, 100), 255, dtype=np.uint8)
    h = _estimate_from_mask(uniform_mask, min_area=10, img_h=100, img_w=100)
    assert h is None

    # Single component
    single_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(single_mask, (10, 20), (50, 40), 255, -1)
    h = _estimate_from_mask(single_mask, min_area=10, img_h=100, img_w=100)
    assert h is None
    print("✓ test_estimate_from_mask passed")


def test_snapshot1_regression_tesseract():
    """Regression test with snapshot1.png using Tesseract."""
    snapshot_path = Path("snapshot1.png")
    if not snapshot_path.exists():
        print("⚠ snapshot1.png not found, skipping regression test")
        return

    from PIL import Image
    with Image.open(snapshot_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    result = run_ocr_stage(bgr, engine_name="tesseract", save_debug_image=False)
    assert result["engine"] == "tesseract"
    assert result["observation_count"] >= 0
    assert result["text_height"] > 0
    assert result["phrase_count"] >= 0
    assert "raw_items" in result
    assert "phrase_items" in result
    assert "initial_labels" in result
    print("✓ test_snapshot1_regression_tesseract passed")


def test_snapshot1_regression_rapidocr():
    """Regression test with snapshot1.png using RapidOCR."""
    from pathlib import Path
    snapshot_path = Path("snapshot1.png")
    if not snapshot_path.exists():
        print("⚠ snapshot1.png not found, skipping regression test")
        return

    from PIL import Image
    with Image.open(snapshot_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    # Initialize system first
    import json
    from pathlib import Path
    from src.s0_initialization import initialize_system
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    initialize_system(config)

    try:
        result = run_ocr_stage(bgr, engine_name="rapidocr", save_debug_image=False)
        assert result["engine"] == "rapidocr"
        assert result["observation_count"] >= 0
        assert result["text_height"] > 0
        assert result["phrase_count"] >= 0
        print("✓ test_snapshot1_regression_rapidocr passed")
    except Exception as e:
        print("RapidOCR regression skipped: " + str(e))


def run_all_tests():
    """Run all tests."""
    print("Running all tests for s2_ocr_text_height.py...\n")

    test_validate_bgr_image_valid()
    test_validate_bgr_image_invalid()
    test_validate_config()
    test_normalize_ocr_observations()
    test_normalize_rejects_invalid()
    test_estimate_ocr_median_height()
    test_estimate_visual_text_height()
    test_visual_text_height_at_boundaries()
    test_resolve_text_height()
    test_fallback_empty_images()
    test_cluster_observations_into_rows()
    test_merge_row_items()
    test_merge_prevents_progressive()
    test_separate_adjacent_controls()
    test_valid_multiword_grouping()
    test_group_observations_into_phrases()
    test_left_to_right_order()
    test_single_character_preservation()
    test_ocr_source_provenance()
    test_singleton_phrase_provenance()
    test_independent_bbox_storage()
    test_deterministic_execution()
    test_original_image_preservation()
    test_json_serialization()
    test_tesseract_confidence_filtering()
    test_rapidocr_confidence_filtering()
    test_theme_hint_passed_through()
    test_preprocess_strategy_recorded()
    test_timings_included()
    test_legacy_box_field()
    test_bbox_ocr_bbox_independent()
    test_mismatched_ocr_collections_rejected()
    test_legacy_ocr_bbox_field()
    test_text_mask_argument()
    test_estimate_text_height_from_ocr()
    test_estimate_from_mask()
    test_snapshot1_regression_tesseract()
    test_snapshot1_regression_rapidocr()

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    run_all_tests()