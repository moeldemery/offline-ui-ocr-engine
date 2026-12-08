"""
S3 - Preprocessing: Edge extraction and text evidence generation (FROZEN)

BLOCK CONTRACT:
    - Emits files ONLY when save_debug_images=True.
    - Pure function; no module-level state.
    - Config: 's3' preferred, 's3_preprocess' legacy fallback.
    - Output: (border_img, text_mask) where border_img contains widget borders
      AND text glyph edges; text_mask isolates text-only evidence for S4.
    - theme_hint is accepted for diagnostics but not used in computation
      (dual-polarity processing makes it unnecessary).
"""


from pathlib import Path
import json
import time
import cv2
import numpy as np
from PIL import Image



# ---------------------------------------------------------------------------
# Input / parameter validation
# ---------------------------------------------------------------------------

def _validate_grayscale_image(gray):
    """Validate grayscale input as nonempty uint8 2D array. Returns (h, w)."""
    if gray is None:
        raise ValueError("Input image is None")
    if not isinstance(gray, np.ndarray):
        raise ValueError("Input must be a NumPy array")
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D array, got ndim={gray.ndim}")
    if gray.dtype != np.uint8:
        raise ValueError(f"Expected uint8 dtype, got {gray.dtype}")
    if gray.size == 0:
        raise ValueError("Input image is empty")
    return gray.shape[0], gray.shape[1]


def _validate_bgr_image(bgr_img: np.ndarray) -> tuple[int, int]:
    """Validate BGR input as nonempty uint8 3D array with 3 channels. Returns (h, w)."""
    if bgr_img is None:
        raise ValueError("Input image is None")
    if not isinstance(bgr_img, np.ndarray):
        raise ValueError("Input must be a NumPy array")
    if bgr_img.ndim != 3:
        raise ValueError(f"Expected 3D array (H,W,3), got ndim={bgr_img.ndim}")
    if bgr_img.shape[2] != 3:
        raise ValueError(f"Expected 3 channels (BGR), got {bgr_img.shape[2]}")
    if bgr_img.dtype != np.uint8:
        raise ValueError(f"Expected uint8 dtype, got {bgr_img.dtype}")
    if bgr_img.size == 0:
        raise ValueError("Input image is empty")
    return bgr_img.shape[0], bgr_img.shape[1]


def _validate_bool_param(value, param_name: str) -> bool:
    """Validate boolean configuration parameter."""
    if not isinstance(value, bool):
        raise ValueError(f"'{param_name}' must be a boolean, got {type(value).__name__}")
    return value


def _validate_numerical_param(value, param_name: str, min_val=None, max_val=None, allow_zero=True) -> float:
    """Validate numerical parameter is finite and within bounds.

    Numeric strings (e.g., "1.5", "2") are explicitly supported and converted to float.
    Boolean values are rejected to prevent implicit True/False -> 1/0 conversion.
    """
    if isinstance(value, bool):
        raise ValueError(f"'{param_name}' must be a number, not boolean")
    try:
        val = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{param_name}' must be a number")
    if not np.isfinite(val):
        raise ValueError(f"'{param_name}' must be finite (not NaN or infinity)")
    if not allow_zero and val <= 0:
        raise ValueError(f"'{param_name}' must be positive")
    if allow_zero and val < 0:
        raise ValueError(f"'{param_name}' must be non-negative")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{param_name}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{param_name}' must be <= {max_val}")
    return val


def _write_png_atomic(target_path: Path, image: np.ndarray) -> None:
    """Write a PNG to *target_path* atomically via temp-file + rename.

    Uses a unique temp filename to avoid concurrent write conflicts,
    then renames over the final path so a partial write never becomes the
    visible artifact on a subsequent run.
    """
    import tempfile
    import os

    # Create a unique temp file in the same directory as target
    target_dir = target_path.parent
    with tempfile.NamedTemporaryFile(
        dir=target_dir,
        prefix=f".{target_path.name}.",
        suffix=".tmp.png",
        delete=False
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        ok = cv2.imwrite(str(tmp_path), image)
    except cv2.error as exc:
        tmp_path.unlink(missing_ok=True)
        raise OSError(f"Failed to write debug PNG to {target_path}: {exc}") from exc
    if not ok:
        # Remove any partial temp file and surface as OSError
        tmp_path.unlink(missing_ok=True)
        raise OSError(f"Failed to write debug PNG to {target_path}")
    # Rename is atomic on POSIX (same-filesystem); on Windows it falls back to
    # CopyFileEx + Delete, which is also safe against partial states.
    try:
        tmp_path.replace(target_path)
    except OSError:
        # Fallback: copy + delete, still avoids leaving a stale .tmp behind
        import shutil
        shutil.copy2(str(tmp_path), str(target_path))
        tmp_path.unlink(missing_ok=True)


def _validate_canny_thresholds(low, high):
    """Validate Canny threshold ordering and range."""
    low = _validate_numerical_param(low, "canny_low", 0, 255)
    high = _validate_numerical_param(high, "canny_high", 0, 255)
    if low >= high:
        raise ValueError("canny_low must be < canny_high")
    return low, high


def _validate_blackhat_thresh(thresh):
    """Validate blackhat threshold range."""
    return _validate_numerical_param(thresh, "blackhat_thresh", 0, 255)


def _validate_morphology_scale(scale):
    """Validate morphology scale factor with bounds to prevent excessive memory.

    This scale controls the size of text-mask kernels in S3 (character and vertical
    grouping). It is distinct from the geometry scale in S4 - it only affects
    preprocessing artifacts, not structural detection. Values outside 0.1-10.0
    could cause either under-detection (too small) or memory pressure (too large).

    Note: The effective scale used for kernel computation is clamped to a minimum
    of 0.5 to prevent excessively small kernels. The requested scale is preserved
    in metadata alongside the effective scale.
    """
    val = _validate_numerical_param(scale, "scale", 0.1, 10.0, allow_zero=False)
    effective = max(0.5, val)
    return effective


def _compute_morphology_params(scale: float, generate_text_mask: bool) -> dict:
    """Calculate morphology kernel sizes. Only called when text-mask is enabled."""
    if not generate_text_mask:
        return {"char_kernel": None, "vertical_kernel_height": None}
    s = max(0.5, float(scale))
    char_k = max(5, int(round(9 * s))) | 1  # odd integer >= 5
    vert_h = max(3, int(round(4 * s)))       # integer >= 3
    # Bound maximum kernel sizes to prevent excessive memory
    char_k = min(char_k, 51)
    vert_h = min(vert_h, 31)
    return {"char_kernel": char_k, "vertical_kernel_height": vert_h}


def extract_borders_and_text_mask_single_polarity(
    gray,
    scale=1.0,
    canny_low=50,
    canny_high=140,
    blackhat_thresh=48,
    *,
    generate_text_mask=True,
):
    """
    Extracts widget borders (Canny) and optional text mask (MORPH_BLACKHAT)
    on a single grayscale polarity.

    Args:
        gray: 2D grayscale uint8 array
        scale: Morphology scale factor (positive, finite)
        canny_low: Lower Canny threshold
        canny_high: Upper Canny threshold (must be > canny_low)
        blackhat_thresh: Threshold for MORPH_BLACKHAT output
        generate_text_mask: Whether to generate text evidence mask (keyword-only)

    Returns:
        (border_edges, text_mask) where text_mask is None if generate_text_mask=False
    """
    h, w = _validate_grayscale_image(gray)
    scale = _validate_morphology_scale(scale)
    canny_low, canny_high = _validate_canny_thresholds(canny_low, canny_high)
    blackhat_thresh = _validate_blackhat_thresh(blackhat_thresh)
    generate_text_mask = _validate_bool_param(generate_text_mask, "generate_text_mask")

    s = max(0.5, float(scale))

    # 1. Border mask: clean Canny edges
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    border_edges = cv2.Canny(blurred, threshold1=canny_low, threshold2=canny_high)

    # 2. Text mask: MORPH_BLACKHAT for dark strokes on light backgrounds
    text_mask = None
    if generate_text_mask:
        kernel_params = _compute_morphology_params(scale, generate_text_mask)
        char_k = kernel_params["char_kernel"]
        vert_h = kernel_params["vertical_kernel_height"]
        char_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (char_k, char_k))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, char_kernel)

        _, text_thresh = cv2.threshold(blackhat, blackhat_thresh, 255, cv2.THRESH_BINARY)

        # Remove tiny anti-aliased noise specks
        aa_clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        text_thresh = cv2.morphologyEx(text_thresh, cv2.MORPH_OPEN, aa_clean_kernel)

        # Light vertical grouping only so tall strokes stay coherent without horizontal bleed
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_h))
        text_mask = cv2.dilate(text_thresh, vert_kernel, iterations=1)

        # Pull back by 1px with a small (2, 2) kernel so text_mask never eats nearby borders
        guard_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        text_mask = cv2.erode(text_mask, guard_kernel, iterations=1)

        # Ensure text_mask does not overwrite strong Canny border lines
        text_mask = cv2.bitwise_and(text_mask, cv2.bitwise_not(border_edges))

    return border_edges, text_mask


def build_border_map_from_array(
    bgr_img,
    scale=1.0,
    theme_hint=None,
    canny_low=50,
    canny_high=140,
    blackhat_thresh=48,
    *,
    generate_text_mask=True,
    save_debug_images=False,
    debug_borders_path=None,
    debug_text_mask_path=None,
):
    """
    Builds border edges and optional text evidence mask from BGR image.
    Uses dual-polarity Canny for structural edges, and optional MORPH_BLACKHAT
    for text evidence (dark strokes on light / light strokes on dark).

    The returned `border_img` contains edges from both widget structures AND
    text glyphs — text is NOT fully removed from the border map. The
    separate `text_mask` isolates text evidence for downstream geometry
    stages to use when splitting merged OCR phrases.

    Args:
        bgr_img: 3-channel uint8 BGR image (H, W, 3)
        config: Optional full configuration dict (from config.json). If provided,
                preprocessing settings are extracted from config["s3_preprocess"].
        scale: Morphology scale factor (S3 text-mask only; distinct from S4 geometry scale)
        theme_hint: Optional theme hint ("dark" or "light")
        canny_low: Lower Canny threshold
        canny_high: Upper Canny threshold
        blackhat_thresh: Threshold for MORPH_BLACKHAT
        generate_text_mask: Whether to generate text evidence mask (keyword-only)
        save_debug_images: Whether to save debug PNGs
        debug_borders_path: Path for debug borders PNG output
        debug_text_mask_path: Path for debug text mask PNG output

    Returns:
        Dictionary with border_img (uint8), text_mask (uint8 or None), and metadata
    """
    start_time = time.perf_counter()

    # Input validation
    h, w = _validate_bgr_image(bgr_img)
    scale = _validate_morphology_scale(scale)
    canny_low, canny_high = _validate_canny_thresholds(canny_low, canny_high)
    blackhat_thresh = _validate_blackhat_thresh(blackhat_thresh)
    generate_text_mask = _validate_bool_param(generate_text_mask, "generate_text_mask")
    save_debug_images = _validate_bool_param(save_debug_images, "save_debug_images")
    if theme_hint is not None:
        if not isinstance(theme_hint, str) or theme_hint not in ("dark", "light"):
            raise ValueError("theme_hint must be 'dark', 'light', or None")

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    # Dual-polarity processing
    edges_pos, mask_pos = extract_borders_and_text_mask_single_polarity(
        gray,
        scale=scale,
        canny_low=canny_low,
        canny_high=canny_high,
        blackhat_thresh=blackhat_thresh,
        generate_text_mask=generate_text_mask,
    )
    edges_inv, mask_inv = extract_borders_and_text_mask_single_polarity(
        cv2.bitwise_not(gray),
        scale=scale,
        canny_low=canny_low,
        canny_high=canny_high,
        blackhat_thresh=blackhat_thresh,
        generate_text_mask=generate_text_mask,
    )

    border_img = cv2.bitwise_or(edges_pos, edges_inv)

    if generate_text_mask:
        combined_text_mask = cv2.bitwise_or(mask_pos, mask_inv)
        # Keep text_mask strictly non-overlapping with border pixels
        combined_text_mask = cv2.bitwise_and(
            combined_text_mask, cv2.bitwise_not(border_img)
        )
    else:
        combined_text_mask = None

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Record effective kernel sizes for debugging
    kernel_params = _compute_morphology_params(scale, generate_text_mask)

    result = {
        "width": w,
        "height": h,
        "requested_scale": scale,
        "effective_scale": max(0.5, float(scale)),
        "theme_hint": theme_hint,
        "canny_low": canny_low,
        "canny_high": canny_high,
        "blackhat_thresh": blackhat_thresh,
        "generate_text_mask": generate_text_mask,
        "effective_kernels": {
            "char_kernel": kernel_params.get("char_kernel"),
            "vertical_kernel_height": kernel_params.get("vertical_kernel_height"),
            "gaussian_blur": 3,
        },
        "border_pixels": int(np.count_nonzero(border_img)),
        "masked_text_pixels": int(np.count_nonzero(combined_text_mask)) if combined_text_mask is not None else 0,
        "elapsed_ms": elapsed_ms,
        "border_img": border_img,
        "text_mask": combined_text_mask,
    }

    if save_debug_images:
        if debug_borders_path is not None:
            _write_png_atomic(debug_borders_path, border_img)
        if combined_text_mask is not None and debug_text_mask_path is not None:
            _write_png_atomic(debug_text_mask_path, combined_text_mask)
        elif combined_text_mask is None and debug_text_mask_path is not None:
            # Stale text-mask from a previous run must not survive
            Path(debug_text_mask_path).unlink(missing_ok=True)

    return result


def build_border_map_from_path(
    image_path,
    scale=1.0,
    theme_hint=None,
    canny_low=50,
    canny_high=140,
    blackhat_thresh=48,
    *,
    generate_text_mask=True,
    save_debug_images=False,
    debug_borders_path=None,
    debug_text_mask_path=None,
    
):
    path = Path(image_path)
    # Standalone (relative) paths resolve against the project directory, not
    # the caller's working directory, so debug writes stay deterministic.
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as pil_img:
        rgb = pil_img.convert("RGB")
        bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)

    return build_border_map_from_array(
        bgr,
        scale=scale,
        theme_hint=theme_hint,
        canny_low=canny_low,
        canny_high=canny_high,
        blackhat_thresh=blackhat_thresh,
        generate_text_mask=generate_text_mask,
        save_debug_images=save_debug_images,
        debug_borders_path=debug_borders_path,
        debug_text_mask_path=debug_text_mask_path,
    )


#--standalone debug execution----------------------------------------------

if __name__ == "__main__":
    import sys
    project_dir = Path(__file__).resolve().parent.parent
    image_path = project_dir / "snapshot1.png"
    
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    borders_path = debug_dir / f"s3_{stem}_borders.png"
    text_mask_path = debug_dir / f"s3_{stem}_text_mask.png"
    output_path = debug_dir / f"s3_{stem}.json"

    if not image_path.exists():
            print(f"Image not found: {image_path}")
            sys.exit(1)
    
    ####. S1
    from src.s1_detect_theme import detect_theme_from_image
    from PIL import Image

    with Image.open(image_path) as pil_img:
            bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    s1_output = detect_theme_from_image(pil_img)
    theme = s1_output.get("detected_theme")
    print(f"Detected theme: {theme}")

    

    result = build_border_map_from_path(
        image_path,
        scale=1.0,
        theme_hint=theme,
        canny_low=50,
        canny_high=140,
        blackhat_thresh=48,
        generate_text_mask=True,
        save_debug_images=True,
        debug_borders_path=borders_path,
        debug_text_mask_path=text_mask_path,

    )

    serializable = {
        k: v for k, v in result.items() if k not in ("border_img", "text_mask")
    }
    output_path.write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )
    print(f"Saved JSON output to {output_path}")
    print(f"Saved borders PNG to {borders_path}")
    if result.get("text_mask") is not None:
        print(f"Saved text mask PNG to {text_mask_path}")
    else:
        print("Text mask generation was disabled")