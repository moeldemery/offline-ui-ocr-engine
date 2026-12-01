"""
Automated tests for s1_detect_theme.py
"""
import json
from pathlib import Path
from PIL import Image

# Import the module under test
from src.s1_detect_theme import detect_theme_from_image


def create_test_image(mode, width, height, color):
    """Create a test image with the given mode and color."""
    if mode == "RGB":
        return Image.new("RGB", (width, height), color)
    elif mode == "L":
        return Image.new("L", (width, height), color)
    elif mode == "RGBA":
        return Image.new("RGBA", (width, height), color)
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def test_completely_dark_image():
    """Test completely dark image (all black)."""
    img = create_test_image("RGB", 100, 100, (0, 0, 0))
    result = detect_theme_from_image(img, threshold=115)
    assert result["detected_theme"] == "dark"
    assert result["median_luma"] == 0.0
    assert result["mean_luma"] == 0.0
    assert result["dark_pixel_ratio"] == 1.0
    assert result["light_pixel_ratio"] == 0.0
    assert abs(result["dark_pixel_ratio"] + result["light_pixel_ratio"] - 1.0) < 0.001
    print("✓ test_completely_dark_image passed")


def test_completely_light_image():
    """Test completely light image (all white)."""
    img = create_test_image("RGB", 100, 100, (255, 255, 255))
    result = detect_theme_from_image(img, threshold=115)
    assert result["detected_theme"] == "light"
    assert result["median_luma"] == 255.0
    assert result["mean_luma"] == 255.0
    assert result["dark_pixel_ratio"] == 0.0
    assert result["light_pixel_ratio"] == 1.0
    assert abs(result["dark_pixel_ratio"] + result["light_pixel_ratio"] - 1.0) < 0.001
    print("✓ test_completely_light_image passed")


def test_threshold_boundary():
    """Test threshold boundary behavior."""
    # At threshold exactly - should be "light" (>= threshold)
    img = create_test_image("L", 100, 100, 115)
    result = detect_theme_from_image(img, threshold=115)
    assert result["detected_theme"] == "light"
    assert result["median_luma"] == 115.0

    # Just below threshold - should be "dark"
    img = create_test_image("L", 100, 100, 114)
    result = detect_theme_from_image(img, threshold=115)
    assert result["detected_theme"] == "dark"
    assert result["median_luma"] == 114.0

    # Just above threshold - should be "light"
    img = create_test_image("L", 100, 100, 116)
    result = detect_theme_from_image(img, threshold=115)
    assert result["detected_theme"] == "light"
    assert result["median_luma"] == 116.0
    print("✓ test_threshold_boundary passed")


def test_mixed_brightness_image():
    """Test mixed-brightness image (gradient)."""
    # Create a gradient image
    img = Image.new("L", (256, 100))
    for x in range(256):
        for y in range(100):
            img.putpixel((x, y), x)

    result = detect_theme_from_image(img, threshold=115)
    # Median of 0-255 gradient is around 127-128
    assert result["detected_theme"] in ("dark", "light")
    assert 0 <= result["median_luma"] <= 255
    assert 0 <= result["dark_pixel_ratio"] <= 1
    assert 0 <= result["light_pixel_ratio"] <= 1
    assert abs(result["dark_pixel_ratio"] + result["light_pixel_ratio"] - 1.0) < 0.001
    print("✓ test_mixed_brightness_image passed")


def test_ambiguity_diagnostics():
    """Test ambiguity diagnostics."""
    # Image with median exactly at threshold
    img = create_test_image("L", 100, 100, 115)
    result = detect_theme_from_image(img, threshold=115, ambiguity_margin=15)
    assert result["theme_margin"] == 0.0
    assert result["theme_ambiguous"] is True
    assert result["ambiguity_margin"] == 15

    # Image with median just outside ambiguity margin
    img = create_test_image("L", 100, 100, 100)
    result = detect_theme_from_image(img, threshold=115, ambiguity_margin=15)
    assert result["theme_margin"] == 15.0
    assert result["theme_ambiguous"] is True  # exactly at margin boundary

    # Image well outside ambiguity margin
    img = create_test_image("L", 100, 100, 50)
    result = detect_theme_from_image(img, threshold=115, ambiguity_margin=15)
    assert result["theme_margin"] == 65.0
    assert result["theme_ambiguous"] is False
    print("✓ test_ambiguity_diagnostics passed")


def test_brightness_ratios():
    """Test brightness ratios sum to approximately 1.0 and use configured threshold."""
    # Test with various images and default threshold
    test_cases = [
        ("RGB", 100, 100, (0, 0, 0)),
        ("RGB", 100, 100, (255, 255, 255)),
        ("RGB", 100, 100, (128, 128, 128)),
        ("L", 100, 100, 0),
        ("L", 100, 100, 255),
        ("L", 100, 100, 128),
    ]

    for mode, w, h, color in test_cases:
        img = create_test_image(mode, w, h, color)
        result = detect_theme_from_image(img)
        total = result["dark_pixel_ratio"] + result["light_pixel_ratio"]
        assert abs(total - 1.0) < 0.001, f"Ratios sum to {total}, not 1.0"

    # Test with gradient
    img = Image.new("L", (256, 100))
    for x in range(256):
        for y in range(100):
            img.putpixel((x, y), x)
    result = detect_theme_from_image(img)
    total = result["dark_pixel_ratio"] + result["light_pixel_ratio"]
    assert abs(total - 1.0) < 0.001
    print("✓ test_brightness_ratios passed")


def test_configurable_brightness_threshold():
    """Test that brightness ratios use the configured threshold parameter."""
    # Create image with all pixels at value 100
    img = create_test_image("L", 100, 100, 100)

    # With threshold=115: all pixels (100) < 115, so dark_pixel_ratio should be 1.0
    result = detect_theme_from_image(img, threshold=115)
    assert result["dark_pixel_ratio"] == 1.0
    assert result["light_pixel_ratio"] == 0.0

    # With threshold=50: all pixels (100) >= 50, so light_pixel_ratio should be 1.0
    result = detect_theme_from_image(img, threshold=50)
    assert result["dark_pixel_ratio"] == 0.0
    assert result["light_pixel_ratio"] == 1.0

    # With threshold=100: pixels at 100 are >= 100, so light_pixel_ratio should be 1.0
    result = detect_theme_from_image(img, threshold=100)
    assert result["dark_pixel_ratio"] == 0.0
    assert result["light_pixel_ratio"] == 1.0

    # With threshold=101: pixels at 100 are < 101, so dark_pixel_ratio should be 1.0
    result = detect_theme_from_image(img, threshold=101)
    assert result["dark_pixel_ratio"] == 1.0
    assert result["light_pixel_ratio"] == 0.0
    print("✓ test_configurable_brightness_threshold passed")


def test_different_resolutions_and_aspect_ratios():
    """Test different screenshot resolutions and aspect ratios."""
    test_cases = [
        (1920, 1080),  # 16:9
        (2766, 1656),  # ~5:3 - like snapshot1
        (1080, 1920),  # Portrait 9:16
        (800, 600),    # 4:3
        (400, 400),    # Square
        (100, 500),    # Tall
        (500, 100),    # Wide
    ]

    for width, height in test_cases:
        img = create_test_image("RGB", width, height, (50, 50, 50))
        result = detect_theme_from_image(img, max_sample_width=320)
        assert result["width"] == width
        assert result["height"] == height
        assert result["sample_width"] <= 320
        assert result["sample_height"] > 0
        # Check aspect ratio preserved (approximately)
        orig_ratio = width / height
        sample_ratio = result["sample_width"] / result["sample_height"]
        assert abs(orig_ratio - sample_ratio) < 0.02, f"Aspect ratio not preserved: {orig_ratio} vs {sample_ratio}"
        assert result["detected_theme"] == "dark"
    print("✓ test_different_resolutions_and_aspect_ratios passed")


def test_invalid_image_inputs():
    """Test invalid image inputs and dimensions."""
    # Not a PIL Image
    try:
        detect_theme_from_image("not an image")
        assert False, "Should have raised TypeError"
    except TypeError as e:
        assert "Pillow Image.Image" in str(e)

    # Invalid dimensions
    img = Image.new("RGB", (0, 100), (255, 255, 255))
    try:
        detect_theme_from_image(img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "dimensions must be positive" in str(e)

    img = Image.new("RGB", (100, 0), (255, 255, 255))
    try:
        detect_theme_from_image(img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "dimensions must be positive" in str(e)

    # Unsupported image mode
    img = Image.new("CMYK", (100, 100), (0, 0, 0, 0))
    try:
        detect_theme_from_image(img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unsupported image mode" in str(e)
    print("✓ test_invalid_image_inputs passed")


def test_invalid_configuration_parameters():
    """Test invalid configuration parameters, including booleans."""
    img = create_test_image("RGB", 100, 100, (128, 128, 128))

    # Invalid threshold - negative
    try:
        detect_theme_from_image(img, threshold=-1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "threshold must be an integer in range" in str(e)

    # Invalid threshold - > 255
    try:
        detect_theme_from_image(img, threshold=256)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "threshold must be an integer in range" in str(e)

    # Invalid threshold - boolean
    try:
        detect_theme_from_image(img, threshold=True)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "threshold must be an integer in range" in str(e)

    try:
        detect_theme_from_image(img, threshold=False)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "threshold must be an integer in range" in str(e)

    # Invalid max_sample_width - zero
    try:
        detect_theme_from_image(img, max_sample_width=0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "max_sample_width must be a positive integer" in str(e)

    # Invalid max_sample_width - negative
    try:
        detect_theme_from_image(img, max_sample_width=-100)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "max_sample_width must be a positive integer" in str(e)

    # Invalid max_sample_width - boolean
    try:
        detect_theme_from_image(img, max_sample_width=True)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "max_sample_width must be a positive integer" in str(e)

    # Invalid ambiguity_margin - negative
    try:
        detect_theme_from_image(img, ambiguity_margin=-1)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "ambiguity_margin must be a non-negative integer" in str(e)

    # Invalid ambiguity_margin - boolean
    try:
        detect_theme_from_image(img, ambiguity_margin=True)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "ambiguity_margin must be a non-negative integer" in str(e)
    print("✓ test_invalid_configuration_parameters passed")


def test_opaque_rgba():
    """Test opaque RGBA images are accepted."""
    img = create_test_image("RGBA", 100, 100, (128, 128, 128, 255))
    result = detect_theme_from_image(img)
    assert result["detected_theme"] in ("dark", "light")
    print("✓ test_opaque_rgba passed")


def test_transparent_rgba():
    """Test transparent RGBA images are rejected."""
    img = create_test_image("RGBA", 100, 100, (128, 128, 128, 128))  # Semi-transparent
    try:
        detect_theme_from_image(img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Transparent RGBA images are not supported" in str(e)

    # Fully transparent
    img = create_test_image("RGBA", 100, 100, (128, 128, 128, 0))
    try:
        detect_theme_from_image(img)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Transparent RGBA images are not supported" in str(e)
    print("✓ test_transparent_rgba passed")


def test_original_image_preservation():
    """Test that the original image is never modified."""
    original_color = (100, 150, 200)
    img = create_test_image("RGB", 100, 100, original_color)
    # Store original pixel
    original_pixel = img.getpixel((50, 50))

    result = detect_theme_from_image(img)

    # Check pixel unchanged
    new_pixel = img.getpixel((50, 50))
    assert original_pixel == new_pixel, "Original image was modified"

    # Check mode unchanged
    assert img.mode == "RGB"
    print("✓ test_original_image_preservation passed")


def test_deterministic_repeated_execution():
    """Test deterministic repeated execution."""
    img = create_test_image("RGB", 100, 100, (123, 45, 67))

    results = []
    for _ in range(5):
        result = detect_theme_from_image(img, threshold=115, max_sample_width=320, ambiguity_margin=15)
        results.append(result)

    # All results should be identical
    for r in results[1:]:
        assert r == results[0], "Non-deterministic results detected"
    print("✓ test_deterministic_repeated_execution passed")


def test_snapshot1_regression():
    """Regression validation against snapshot1.png."""
    snapshot_path = Path("snapshot1.png")
    if not snapshot_path.exists():
        print("⚠ snapshot1.png not found, skipping regression test")
        return

    with Image.open(snapshot_path) as img:
        result = detect_theme_from_image(img, threshold=115)

    # Should still classify as dark
    assert result["detected_theme"] == "dark", f"Expected dark, got {result['detected_theme']}"

    # Original fields should match previous output
    assert result["median_luma"] == 26.0
    assert result["mean_luma"] == 33.26
    assert result["threshold"] == 115
    assert result["width"] == 2766
    assert result["height"] == 1656

    # New fields should be present and valid
    assert "ambiguity_margin" in result
    assert "theme_margin" in result
    assert "theme_ambiguous" in result
    assert "dark_pixel_ratio" in result
    assert "light_pixel_ratio" in result
    assert "sample_width" in result
    assert "sample_height" in result

    assert result["ambiguity_margin"] == 15
    assert result["theme_margin"] == 89.0
    assert result["theme_ambiguous"] is False
    assert abs(result["dark_pixel_ratio"] + result["light_pixel_ratio"] - 1.0) < 0.001
    assert result["sample_width"] == 320
    assert result["sample_height"] == 191
    print("✓ test_snapshot1_regression passed")


def test_grayscale_mode():
    """Test grayscale (L mode) images."""
    img = create_test_image("L", 100, 100, 100)
    result = detect_theme_from_image(img)
    assert result["detected_theme"] == "dark"
    assert result["median_luma"] == 100.0
    print("✓ test_grayscale_mode passed")


def test_supported_image_modes():
    """Test all supported image modes."""
    # RGB
    img = create_test_image("RGB", 100, 100, (100, 100, 100))
    result = detect_theme_from_image(img)
    assert result["detected_theme"] == "dark"

    # L (grayscale)
    img = create_test_image("L", 100, 100, 100)
    result = detect_theme_from_image(img)
    assert result["detected_theme"] == "dark"

    # Opaque RGBA
    img = create_test_image("RGBA", 100, 100, (100, 100, 100, 255))
    result = detect_theme_from_image(img)
    assert result["detected_theme"] == "dark"
    print("✓ test_supported_image_modes passed")


def run_all_tests():
    """Run all tests."""
    print("Running all tests for s1_detect_theme.py...\n")

    test_completely_dark_image()
    test_completely_light_image()
    test_threshold_boundary()
    test_mixed_brightness_image()
    test_ambiguity_diagnostics()
    test_brightness_ratios()
    test_configurable_brightness_threshold()
    test_different_resolutions_and_aspect_ratios()
    test_invalid_image_inputs()
    test_invalid_configuration_parameters()
    test_opaque_rgba()
    test_transparent_rgba()
    test_original_image_preservation()
    test_deterministic_repeated_execution()
    test_snapshot1_regression()
    test_grayscale_mode()
    test_supported_image_modes()

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    run_all_tests()