"""
S1 - Global image calibration (FROZEN)

Detects whether an image is predominantly light or dark based on median luma.

BLOCK CONTRACT:
    - Emits NO files. All diagnostics live in the returned dict.(except standalone/debug)
    - Pure function: no module-level state, no side effects.
    - Standalone run prints to stdout only (no file writes).
    - Config is read from either the 's1_theme' namespace.
"""

from PIL import Image, ImageStat


def detect_theme_from_image(
        img: Image.Image,
        threshold: int = 115,
        max_sample_width: int = 320,
        ambiguity_margin: int = 15
        ) -> dict:
    """
    Detect whether the image is predominantly light or dark based on median luma.

    Args:
        img: A Pillow Image.Image instance. Supported modes: RGB, L (grayscale),
             and opaque RGBA. Transparent RGBA images are rejected.
        threshold: Median luma threshold in range [0, 255]. Values below threshold
                   are classified as "dark", values at or above as "light".
                   Default is 115. Also used as the histogram split point for
                   dark/light pixel ratios.
        max_sample_width: Maximum width for downsampling. The image is resized
                          maintaining aspect ratio. Must be a positive integer.
                          Default is 320.
        ambiguity_margin: Margin around the threshold for ambiguity detection.
                          If median_luma is within [threshold - margin, threshold + margin],
                          theme_ambiguous is set to True. Must be a non-negative integer.
                          Default is 15.

    Returns:
        A dictionary containing:
        - detected_theme: "dark" or "light" based on median luma vs threshold
        - median_luma: Median luma value from downsampled grayscale thumbnail (float, 2 decimals)
        - mean_luma: Mean luma value from downsampled grayscale thumbnail (float, 2 decimals)
        - threshold: The threshold value used
        - ambiguity_margin: The ambiguity margin value used
        - theme_margin: Absolute difference between median_luma and threshold (float, 2 decimals)
        - theme_ambiguous: Boolean indicating if median_luma is within ambiguity_margin of threshold
        - dark_pixel_ratio: Ratio of pixels < threshold in the grayscale thumbnail (float, 4 decimals)
        - light_pixel_ratio: Ratio of pixels >= threshold in the grayscale thumbnail (float, 4 decimals)
        - width: Original image width in pixels
        - height: Original image height in pixels
        - sample_width: Downsampled thumbnail width in pixels
        - sample_height: Downsampled thumbnail height in pixels

    Raises:
        TypeError: If img is not a Pillow Image.Image instance.
        ValueError: If image dimensions are not positive, or if configuration
                    parameters are invalid (wrong type, out of range, or boolean).
    """
    # Validate input image
    if not isinstance(img, Image.Image):
        raise TypeError("img must be a Pillow Image.Image instance")

    # Validate configuration parameters (reject booleans explicitly)
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0 or threshold > 255:
        raise ValueError("threshold must be an integer in range [0, 255]")
    if isinstance(max_sample_width, bool) or not isinstance(max_sample_width, int) or max_sample_width <= 0:
        raise ValueError("max_sample_width must be a positive integer")
    if isinstance(ambiguity_margin, bool) or not isinstance(ambiguity_margin, int) or ambiguity_margin < 0:
        raise ValueError("ambiguity_margin must be a non-negative integer")

    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    # Check image mode - accept RGB, grayscale, and opaque RGBA , Palette PNG
    supported_modes = {"RGB", "L", "RGBA", "P"}
    if img.mode not in supported_modes:
        raise ValueError(f"Unsupported image mode: {img.mode}. Supported modes: RGB, L, RGBA")

    # Reject transparent RGBA images (images with any transparency)
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        try:
            if alpha.getextrema()[0] < 255:
                raise ValueError("Transparent RGBA images are not supported. Provide an opaque image.")
        finally:
            alpha.close()

    # Downsample the image maintaining aspect ratio
    sample_width = min(width, max_sample_width)
    sample_height = max(1, int(height * (sample_width / width)))

    # Create a grayscale thumbnail for efficient luma computation
    gray_thumb = img.convert("L").resize(
        (sample_width, sample_height), Image.Resampling.BILINEAR
    )
    try:
        hist = gray_thumb.histogram()

        # Compute median and mean luma values from the grayscale thumbnail histogram
        stat = ImageStat.Stat(hist)
        median_luma = float(stat.median[0])
        mean_luma = float(stat.mean[0])

        # Calculate brightness ratios from histogram using configured threshold
        total_pixels = sum(hist)
        dark_pixels = sum(hist[:threshold])    # pixels with value < threshold
        light_pixels = sum(hist[threshold:])   # pixels with value >= threshold
        dark_pixel_ratio = round(dark_pixels / total_pixels, 4) if total_pixels > 0 else 0.0
        light_pixel_ratio = round(light_pixels / total_pixels, 4) if total_pixels > 0 else 0.0

        detected = "dark" if median_luma < threshold else "light"
        theme_margin = round(abs(median_luma - threshold), 2)
        theme_ambiguous = abs(median_luma - threshold) <= ambiguity_margin

        return {
            "detected_theme": detected,
            "median_luma": round(median_luma, 2),
            "mean_luma": round(mean_luma, 2),
            "threshold": threshold,
            "ambiguity_margin": ambiguity_margin,
            "theme_margin": theme_margin,
            "theme_ambiguous": theme_ambiguous,
            "dark_pixel_ratio": dark_pixel_ratio,
            "light_pixel_ratio": light_pixel_ratio,
            "width": width,
            "height": height,
            "sample_width": sample_width,
            "sample_height": sample_height,
        }
    finally:
        gray_thumb.close()


# ---------------------------------------------------------------------------
# Standalone debug execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from pathlib import Path
    import json

    project_dir = Path(__file__).resolve().parent.parent
    image_path = project_dir / "snapshot1.png"
    debug_dir = project_dir / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)
    output_path = debug_dir / f"s1_{image_path.stem}.json"

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        raise SystemExit(1)

    with Image.open(image_path) as img:
        metrics = detect_theme_from_image(img, threshold=115, max_sample_width=320, ambiguity_margin=15)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Saved JSON output to {output_path}")