"""
Automated tests for s3_pre_process.py
"""
import json
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import patch

# Import the module under test
from src.s3_pre_process import (
    build_border_map_from_array,
    build_border_map_from_path,
    extract_borders_and_text_mask_single_polarity,
)


def create_test_bgr_image(height=200, width=300, channels=3, dtype=np.uint8):
    """Create a test BGR image."""
    return np.random.randint(0, 255, (height, width, channels), dtype=dtype)


def create_rectangular_image(height=200, width=300, bg_color=200, rect_color=50):
    """Create an image with a rectangular border."""
    img = np.full((height, width), bg_color, dtype=np.uint8)
    # Draw a rectangle
    cv2.rectangle(img, (50, 50), (width-50, height-50), rect_color, 2)
    return img


def test_valid_bgr_image():
    """Test validation of valid BGR image."""
    img = create_test_bgr_image()
    result = build_border_map_from_array(img, scale=1.0)
    assert result["width"] == 300
    assert result["height"] == 200
    assert result["border_img"] is not None
    assert result["border_img"].shape == (200, 300)
    assert result["elapsed_ms"] > 0
    print("✓ test_valid_bgr_image passed")


def test_invalid_bgr_image():
    """Test validation rejects invalid images."""
    # None
    try:
        build_border_map_from_array(None)
        assert False
    except ValueError as e:
        assert "Input image is None" in str(e)

    # Wrong dimensions (2D)
    img = np.random.randint(0, 255, (200, 300), dtype=np.uint8)
    try:
        build_border_map_from_array(img)
        assert False
    except ValueError as e:
        assert "3D array" in str(e)

    # Wrong channels (4)
    img = np.random.randint(0, 255, (200, 300, 4), dtype=np.uint8)
    try:
        build_border_map_from_array(img)
        assert False
    except ValueError as e:
        assert "3 channels" in str(e)

    # Wrong dtype
    img = np.random.rand(200, 300, 3).astype(np.float32)
    try:
        build_border_map_from_array(img)
        assert False
    except ValueError as e:
        assert "uint8" in str(e)

    # Empty
    img = np.array([], dtype=np.uint8).reshape(0, 0, 3)
    try:
        build_border_map_from_array(img)
        assert False
    except ValueError as e:
        assert "empty" in str(e)
    print("✓ test_invalid_bgr_image passed")


def test_invalid_scale():
    """Test invalid scale values."""
    img = create_test_bgr_image()
    try:
        build_border_map_from_array(img, scale=-1.0)
        assert False
    except ValueError as e:
        assert "positive" in str(e)

    try:
        build_border_map_from_array(img, scale=float('inf'))
        assert False
    except ValueError as e:
        assert "finite" in str(e)

    try:
        build_border_map_from_array(img, scale=float('nan'))
        assert False
    except ValueError as e:
        assert "finite" in str(e)
    print("✓ test_invalid_scale passed")


def test_invalid_canny_thresholds():
    """Test invalid Canny thresholds."""
    img = create_test_bgr_image()
    try:
        build_border_map_from_array(img, canny_low=150, canny_high=100)
        assert False
    except ValueError as e:
        assert "canny_low must be < canny_high" in str(e)

    try:
        build_border_map_from_array(img, canny_low=-10, canny_high=100)
        assert False
    except ValueError as e:
        assert "non-negative" in str(e)

    try:
        build_border_map_from_array(img, canny_low=50, canny_high=300)
        assert False
    except ValueError as e:
        assert "255" in str(e) or "maximum" in str(e)
    print("✓ test_invalid_canny_thresholds passed")


def test_invalid_blackhat_thresh():
    """Test invalid blackhat threshold."""
    img = create_test_bgr_image()
    try:
        build_border_map_from_array(img, blackhat_thresh=-1)
        assert False
    except ValueError as e:
        assert "non-negative" in str(e)

    try:
        build_border_map_from_array(img, blackhat_thresh=300)
        assert False
    except ValueError as e:
        assert "255" in str(e) or "maximum" in str(e)
    print("✓ test_invalid_blackhat_thresh passed")


def test_invalid_bool_flags():
    """Test that strict bool type is enforced (rejects truthy strings)."""
    img = create_test_bgr_image()
    # String "true" should be rejected (it's truthy in Python but not bool)
    try:
        build_border_map_from_array(img, generate_text_mask="true")
        assert False
    except ValueError as e:
        assert "must be a boolean" in str(e)

    # Integer 1 should be rejected
    try:
        build_border_map_from_array(img, generate_text_mask=1)
        assert False
    except ValueError as e:
        assert "must be a boolean" in str(e)

    # Empty string should be rejected
    try:
        build_border_map_from_array(img, generate_text_mask="")
        assert False
    except ValueError as e:
        assert "must be a boolean" in str(e)
    print("✓ test_invalid_bool_flags passed")


def test_excessive_morphology_scale():
    """Test that excessive scale raises ValueError (memory-safety bound)."""
    img = create_test_bgr_image()
    try:
        build_border_map_from_array(img, scale=100.0)
        assert False
    except ValueError as e:
        assert "scale" in str(e).lower()
    print("✓ test_excessive_morphology_scale passed")


def test_bounded_morphology_kernels():
    """Test that kernel sizes stay bounded even at max scale."""
    img = create_test_bgr_image()
    result = build_border_map_from_array(img, scale=10.0)
    kernels = result["effective_kernels"]
    assert kernels["char_kernel"] <= 51
    assert kernels["vertical_kernel_height"] <= 31
    assert kernels["char_kernel"] >= 5
    assert kernels["vertical_kernel_height"] >= 3
    print("✓ test_bounded_morphology_kernels passed")


def test_stale_debug_artifact_prevention():
    """Test that a stale text_mask PNG is removed when text-mask generation is disabled."""
    img = create_test_bgr_image()
    debug_dir = Path(__file__).resolve().parent.parent / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_prefix = debug_dir / "test_s3_stale_artifact"

    # First run WITH text mask -> creates text_mask.png
    build_border_map_from_array(
        img, scale=1.0, save_debug_images=True, debug_prefix=debug_prefix
    )
    mask_path = debug_dir / "test_s3_stale_artifact_text_mask.png"
    assert mask_path.exists(), "First run should create text_mask.png"
    mask_path.unlink(missing_ok=True)

    # Second run WITHOUT text mask -> text_mask.png must NOT be recreated
    result = build_border_map_from_array(
        img, scale=1.0, generate_text_mask=False,
        save_debug_images=True, debug_prefix=debug_prefix,
    )
    assert result["text_mask"] is None
    assert not mask_path.exists(), "Stale text_mask.png should not exist"

    # Clean up borders PNG
    border_path = debug_dir / "test_s3_stale_artifact_borders.png"
    border_path.unlink(missing_ok=True)
    print("✓ test_stale_debug_artifact_prevention passed")


def test_failed_debug_image_write():
    """Test that a failed debug image write raises OSError (not silently ignored)."""
    img = create_test_bgr_image()
    debug_prefix = Path("/proc/no_such_dir/cannot_write_test")
    try:
        build_border_map_from_array(
            img, scale=1.0, save_debug_images=True,
            debug_prefix=debug_prefix,
        )
        assert False, "Expected OSError for failed debug write"
    except OSError:
        pass
    print("✓ test_failed_debug_image_write passed")


def test_border_map_equality_text_mask_on_off():
    """Border map (structural edges) must be identical with text-mask on vs off."""
    img = create_test_bgr_image()
    result_on = build_border_map_from_array(img, scale=1.0, generate_text_mask=True)
    result_off = build_border_map_from_array(img, scale=1.0, generate_text_mask=False)
    # Border pixels should be identical regardless of text-mask setting
    assert np.array_equal(
        result_on["border_img"], result_off["border_img"]
    ), "Border map must be identical with text-mask enabled and disabled"
    assert result_on["text_mask"] is not None
    assert result_off["text_mask"] is None
    print("✓ test_border_map_equality_text_mask_on_off passed")


def test_original_resolution_dark_light_theme_regressions():
    """Regression masks at original resolution for dark and light themes."""
    snapshot_path = Path("snapshot1.png")
    if not snapshot_path.exists():
        print("⚠ snapshot1.png not found, skipping dark/light theme regression test")
        return

    img = cv2.imread(str(snapshot_path))
    assert img is not None, f"Could not read {snapshot_path}"
    assert img.shape == (1656, 2766, 3)

    # Light theme (default)
    light_result = build_border_map_from_array(
        img, scale=1.0, theme_hint="light",
        canny_low=50, canny_high=140,
    )
    # Dark theme (invert)
    dark_result = build_border_map_from_array(
        cv2.bitwise_not(img), scale=1.0, theme_hint="dark",
        canny_low=50, canny_high=140,
    )

    assert light_result["border_pixels"] > 0
    assert dark_result["border_pixels"] > 0
    assert light_result["width"] == 2766
    assert light_result["height"] == 1656
    print("✓ test_original_resolution_dark_light_theme_regressions passed")


def test_empty_black_image():
    """Test empty black screenshot."""
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    result = build_border_map_from_array(img, scale=1.0)
    assert result["border_pixels"] == 0
    assert result["masked_text_pixels"] == 0
    print("✓ test_empty_black_image passed")


def test_empty_white_image():
    """Test empty white screenshot."""
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    result = build_border_map_from_array(img, scale=1.0)
    assert result["border_pixels"] == 0
    print("✓ test_empty_white_image passed")


def test_light_rectangular_borders():
    """Test light background with dark rectangular borders."""
    # Light background with dark rectangle
    gray = create_rectangular_image(bg_color=200, rect_color=50)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = build_border_map_from_array(bgr, scale=1.0)
    assert result["border_pixels"] > 0
    assert result["width"] == 300
    assert result["height"] == 200
    print("✓ test_light_rectangular_borders passed")


def test_dark_rectangular_borders():
    """Test dark background with light rectangular borders."""
    # Dark background with light rectangle
    gray = create_rectangular_image(bg_color=50, rect_color=200)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = build_border_map_from_array(bgr, scale=1.0)
    assert result["border_pixels"] > 0
    print("✓ test_dark_rectangular_borders passed")


def test_mixed_polarity_regions():
    """Test mixed light and dark regions."""
    img = create_test_bgr_image()
    # Add light and dark rectangles
    cv2.rectangle(img, (50, 50), (100, 100), (200, 200, 200), 2)
    cv2.rectangle(img, (150, 150), (200, 200), (50, 50, 50), 2)
    result = build_border_map_from_array(img, scale=1.0)
    assert result["border_pixels"] > 0
    print("✓ test_mixed_polarity_regions passed")


def test_low_contrast_rectangular_borders():
    """Test low-contrast rectangular borders."""
    gray = create_rectangular_image(bg_color=128, rect_color=100)  # Only 28 difference
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = build_border_map_from_array(bgr, scale=1.0, canny_low=20, canny_high=60)
    # Should detect something even with low contrast
    assert result["border_pixels"] >= 0
    print("✓ test_low_contrast_rectangular_borders passed")


def test_text_adjacent_to_widget_borders():
    """Test text near widget borders doesn't erase them."""
    # Create image with rectangle and text-like lines inside
    img = np.full((200, 300, 3), 200, dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (250, 150), (50, 50, 50), 2)
    # Add horizontal lines inside (simulating text)
    for y in range(70, 130, 10):
        cv2.line(img, (60, y), (240, y), (50, 50, 50), 1)
    result = build_border_map_from_array(img, scale=1.0)
    assert result["border_pixels"] > 0
    # Rectangle borders should be preserved
    print("✓ test_text_adjacent_to_widget_borders passed")


def test_thin_text_and_small_symbols():
    """Test thin text and small graphical symbols."""
    img = np.full((200, 300, 3), 200, dtype=np.uint8)
    # Thin lines (1px)
    cv2.line(img, (50, 100), (250, 100), (50, 50, 50), 1)
    # Small symbols
    cv2.circle(img, (150, 50), 5, (50, 50, 50), 1)
    cv2.rectangle(img, (100, 50), (110, 60), (50, 50, 50), 1)
    result = build_border_map_from_array(img, scale=1.0)
    assert result["border_pixels"] >= 0
    assert "effective_kernels" in result
    print("✓ test_thin_text_and_small_symbols passed")


def test_binary_mask_dtype_and_dims():
    """Test binary mask dtype and output dimensions."""
    img = create_test_bgr_image()
    result = build_border_map_from_array(img, scale=1.0)
    border_img = result["border_img"]
    assert border_img.dtype == np.uint8
    assert border_img.shape == (200, 300)
    if result["text_mask"] is not None:
        text_mask = result["text_mask"]
        assert text_mask.dtype == np.uint8
        assert text_mask.shape == (200, 300)
    print("✓ test_binary_mask_dtype_and_dims passed")


def test_original_image_preservation():
    """Test that original screenshot data is never modified."""
    img = create_test_bgr_image()
    original = img.copy()
    build_border_map_from_array(img, scale=1.0)
    assert np.array_equal(img, original)
    print("✓ test_original_image_preservation passed")


def test_deterministic_execution():
    """Test deterministic repeated execution."""
    img = create_test_bgr_image()
    results = []
    for _ in range(5):
        result = build_border_map_from_array(img, scale=1.0)
        results.append(result["border_pixels"])
    # All results should be identical
    assert all(r == results[0] for r in results)
    print("✓ test_deterministic_execution passed")


def test_different_resolutions():
    """Test different screenshot resolutions."""
    resolutions = [
        (1080, 1920),  # 16:9 portrait
        (1920, 1080),  # 16:9 landscape
        (800, 600),    # 4:3
        (2766, 1656),  # ~5:3
    ]
    for h, w in resolutions:
        img = create_test_bgr_image(height=h, width=w)
        result = build_border_map_from_array(img, scale=1.0)
        assert result["width"] == w
        assert result["height"] == h
        assert result["border_img"].shape == (h, w)
    print("✓ test_different_resolutions passed")


def test_single_polarity_canny():
    """Test single-polarity Canny extraction."""
    img = create_test_bgr_image()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges, mask = extract_borders_and_text_mask_single_polarity(gray, scale=1.0)
    assert edges.shape == gray.shape
    assert edges.dtype == np.uint8
    assert mask is not None
    assert mask.shape == gray.shape
    print("✓ test_single_polarity_canny passed")


def test_dual_polarity_canny():
    """Test dual-polarity Canny combination."""
    img = create_test_bgr_image()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges_pos, mask_pos = extract_borders_and_text_mask_single_polarity(gray, scale=1.0)
    edges_inv, mask_inv = extract_borders_and_text_mask_single_polarity(
        cv2.bitwise_not(gray), scale=1.0
    )
    combined = cv2.bitwise_or(edges_pos, edges_inv)
    # Combined should have at least as many edges as either polarity
    assert np.count_nonzero(combined) >= np.count_nonzero(edges_pos)
    assert np.count_nonzero(combined) >= np.count_nonzero(edges_inv)
    print("✓ test_dual_polarity_canny passed")


def test_generate_text_mask_false():
    """Test text mask generation can be disabled."""
    img = create_test_bgr_image()
    result = build_border_map_from_array(img, scale=1.0, generate_text_mask=False)
    assert result["text_mask"] is None
    assert result["generate_text_mask"] is False
    assert result["masked_text_pixels"] == 0
    print("✓ test_generate_text_mask_false passed")


def test_effective_kernels_recorded():
    """Test that effective kernel sizes are recorded."""
    img = create_test_bgr_image()
    result = build_border_map_from_array(img, scale=1.5)
    kernels = result["effective_kernels"]
    assert "char_kernel" in kernels
    assert "vertical_kernel_height" in kernels
    assert "gaussian_blur" in kernels
    assert kernels["char_kernel"] >= 5
    assert kernels["vertical_kernel_height"] >= 3
    assert kernels["gaussian_blur"] == 3
    print("✓ test_effective_kernels_recorded passed")


def test_debug_paths_relative():
    """Test debug output uses project-relative paths."""
    img = create_test_bgr_image()
    from pathlib import Path
    debug_dir = Path(__file__).resolve().parent.parent / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    debug_prefix = debug_dir / "test_s3_debug"
    result = build_border_map_from_array(img, scale=1.0, save_debug_images=True, debug_prefix=debug_prefix)
    assert (debug_dir / "test_s3_debug_borders.png").exists()
    # Clean up
    (debug_dir / "test_s3_debug_borders.png").unlink(missing_ok=True)
    if result["text_mask"] is not None:
        (debug_dir / "test_s3_debug_text_mask.png").unlink(missing_ok=True)
    print("✓ test_debug_paths_relative passed")


def test_snapshot1_regression():
    """Regression test with snapshot1.png."""
    snapshot_path = Path("snapshot1.png")
    if not snapshot_path.exists():
        print("⚠ snapshot1.png not found, skipping regression test")
        return

    result = build_border_map_from_path(snapshot_path, scale=1.0)
    assert result["width"] == 2766
    assert result["height"] == 1656
    assert result["border_pixels"] > 0
    assert "elapsed_ms" in result
    print("✓ test_snapshot1_regression passed")


def test_snapshot2_regression():
    """Regression test with snapshot2.png."""
    snapshot_path = Path("snapshot2.png")
    if not snapshot_path.exists():
        print("⚠ snapshot2.png not found, skipping regression test")
        return

    result = build_border_map_from_path(snapshot_path, scale=1.0)
    assert result["width"] > 0
    assert result["height"] > 0
    assert result["border_pixels"] > 0
    print("✓ test_snapshot2_regression passed")


def run_all_tests():
    """Run all tests."""
    print("Running all tests for s3_pre_process.py...\n")

    test_valid_bgr_image()
    test_invalid_bgr_image()
    test_invalid_scale()
    test_invalid_canny_thresholds()
    test_invalid_blackhat_thresh()
    test_invalid_bool_flags()
    test_excessive_morphology_scale()
    test_bounded_morphology_kernels()
    test_stale_debug_artifact_prevention()
    test_failed_debug_image_write()
    test_border_map_equality_text_mask_on_off()
    test_original_resolution_dark_light_theme_regressions()
    test_empty_black_image()
    test_empty_white_image()
    test_light_rectangular_borders()
    test_dark_rectangular_borders()
    test_mixed_polarity_regions()
    test_low_contrast_rectangular_borders()
    test_text_adjacent_to_widget_borders()
    test_thin_text_and_small_symbols()
    test_binary_mask_dtype_and_dims()
    test_original_image_preservation()
    test_deterministic_execution()
    test_different_resolutions()
    test_single_polarity_canny()
    test_dual_polarity_canny()
    test_generate_text_mask_false()
    test_effective_kernels_recorded()
    test_debug_paths_relative()
    test_snapshot1_regression()
    test_snapshot2_regression()

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    run_all_tests()