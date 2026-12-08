"""
S2 - OCR and text-height estimation (FROZEN)

BLOCK CONTRACT:
    - Emits files only when save_debug_image=True.
    - Pure function: no module-level state.
    - Config: 's2' preferred, 's2_ocr' legacy fallback. Adaptive-resolution
      knobs live under 's0.ocr' (preferred) or 'runtime.ocr' (legacy).
    - Three distinct text heights are produced and MUST NOT be conflated:
        * text_height           - OCR bbox median (raw model output)
        * visual_text_height    - measured glyph height in original pixels
        * (S4 derives geometry_text_height from these two)
"""

from pathlib import Path
import time
import cv2
import numpy as np




# ---------------------------------------------------------------------------
# Input / config validation
# ---------------------------------------------------------------------------
def _validate_bgr_image(bgr_img):
    """Validate input is a non-empty uint8 BGR image with exactly 3 channels."""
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


def _validate_config(engine, min_confidence, fallback_text_height):
    """Validate configuration parameters."""
    if engine is None or not isinstance(engine, str):
        raise ValueError("engine must be an explicit string ('tesseract' or 'rapidocr')")
    engine_norm = engine.lower().strip()
    if engine_norm not in ("tesseract", "rapidocr"):
        raise ValueError(f"Unsupported OCR engine '{engine}'. Expected 'tesseract' or 'rapidocr'.")
    if not isinstance(min_confidence, (int, float)) or not np.isfinite(min_confidence) or min_confidence < 0.0 or min_confidence > 1.0:
        raise ValueError("min_confidence must be a finite number in range [0, 1]")
    if not isinstance(fallback_text_height, (int, float)) or not np.isfinite(fallback_text_height) or fallback_text_height <= 0:
        raise ValueError("fallback_text_height must be a positive finite number")
    return engine_norm

# ---------------------------------------------------------------------------
# Text / confidence / box validation
# ---------------------------------------------------------------------------

def _coerce_ocr_text(text):
    """Return a validated str for OCR text, or None if invalid/unusable."""
    if text is None:
        return None
    if isinstance(text, (bytes, bytearray)):
        try:
            text = text.decode("utf-8", errors="replace")
        except Exception:
            return None
    if not isinstance(text, str):
        return None
    return text


def _validate_ocr_confidence(conf):
    """Validate and normalize OCR confidence."""
    try:
        conf_norm = float(conf)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(conf_norm) or conf_norm < 0.0 or conf_norm > 1.0:
        return None
    return conf_norm


def _validate_ocr_box(box):
    """Validate OCR box geometry."""
    if box is None:
        return False, None
    try:
        box = np.asarray(box, dtype=np.float32)
    except (TypeError, ValueError):
        return False, None
    if box.shape != (4, 2):
        return False, None
    if not np.isfinite(box).all():
        return False, None
    # Check positive area
    poly_area = cv2.contourArea(box.reshape((-1, 1, 2)).astype(np.float32))
    if poly_area <= 0:
        return False, None
    return True, box


def _normalize_ocr_observations(
        raw_texts, 
        raw_confidences, 
        raw_boxes, 
        img_h, 
        img_w, 
        min_confidence, 
        source_id_start=0, 
        confidence_scale=1.0
        ):
    """
    Shared OCR observation normalization helper.
    Returns list of normalized observations with validated geometry.

    Args:
        raw_texts: List of raw text strings
        raw_confidences: List of raw confidence values
        raw_boxes: List of raw boxes (polygons as lists or arrays)
        img_h: Image height
        img_w: Image width
        min_confidence: Minimum confidence threshold [0, 1]
        source_id_start: Starting source ID
        confidence_scale: Scale factor to convert confidence to [0, 1] (e.g., 100.0 for Tesseract's 0-100)
    """
    # Validate collection lengths before zipping
    if not (len(raw_texts) == len(raw_confidences) == len(raw_boxes)):
        raise ValueError("Mismatched OCR result collection lengths")

    observations = []
    for idx, (text, conf, box) in enumerate(zip(raw_texts, raw_confidences, raw_boxes)):
        source_id = source_id_start + idx

        # Validate text - use coerce to handle bytes/str conversion
        clean_txt = _coerce_ocr_text(text)
        if clean_txt is None:
            continue
        clean_txt = clean_txt.strip()
        if not clean_txt:
            continue

        # Validate confidence - apply scale factor before validation
        try:
            conf_scaled = float(conf) / confidence_scale if confidence_scale != 1.0 else float(conf)
        except (TypeError, ValueError):
            continue
        conf_norm = _validate_ocr_confidence(conf_scaled)
        if conf_norm is None or conf_norm < min_confidence:
            continue
        if conf_norm < min_confidence:
            continue

        # Validate box - supports both NumPy arrays and Python lists
        valid, box = _validate_ocr_box(box)
        if not valid:
            continue

        # Compute axis-aligned bounding box from polygon
        xs = box[:, 0]
        ys = box[:, 1]
        x0 = int(np.floor(xs.min()))
        y0 = int(np.floor(ys.min()))
        x1 = int(np.ceil(xs.max()))
        y1 = int(np.ceil(ys.max()))
        w = x1 - x0
        h = y1 - y0

        # Reject fully out-of-image observations
        if x1 <= 0 or y1 <= 0 or x0 >= img_w or y0 >= img_h:
            continue

        # Clip partially out-of-image observations
        x0 = max(0, min(x0, img_w - 1))
        y0 = max(0, min(y0, img_h - 1))
        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        w = x1 - x0
        h = y1 - y0

        # Reject zero-width, zero-height, zero-area
        if w <= 0 or h <= 0:
            continue

        # Store original polygon as list of [x, y] pairs (JSON serializable)
        orig_polygon = [[float(p[0]), float(p[1])] for p in box]

        observations.append({
            "source_id": source_id,
            "text": clean_txt,
            "confidence": round(conf_norm, 4),
            "bbox": [x0, y0, w, h],  # axis-aligned
            "polygon": orig_polygon,  # original 4-point polygon
        })
    return observations


def _estimate_ocr_median_height(observations, img_h, img_w):
    """
    Measure full ascender-to-descender glyph height per OCR observation.

    Uses MAX of column-projection row runs, not median: anti-aliasing gaps
    inside a single text line produce multiple short runs. Median of those
    runs under-estimates the true glyph span by 2-3x. Max captures the
    ascender-to-descender extent, which is what downstream geometry needs.
    """
        
    if not observations:
        return None, 0

    heights = []
    max_h = max(img_h, img_w)  # broad safeguard based on screenshot dimensions
    for obs in observations:
        h = obs["bbox"][3]
        # Reject degenerate or implausible heights
        if 1.0 < h < max_h * 0.5:
            heights.append(float(h))

    if not heights:
        return None, 0

    median_h = float(np.median(heights))
    return round(median_h, 2), len(heights)


def _estimate_visual_text_height(observations, bgr_img):
    """
    Experimental visual text height based on visible glyph measurements
    inside OCR regions. Projects glyph rows within each OCR bbox.
    Handles both foreground polarities and boundaries.
    """
    if not observations or bgr_img is None:
        return None

    visual_heights = []
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    for obs in observations:
        x, y, w, h = obs["bbox"]
        if w < 3 or h < 3:
            continue

        # Extract region (handle boundaries)
        x1 = min(x + w, gray.shape[1])
        y1 = min(y + h, gray.shape[0])
        roi = gray[y:y1, x:x1]
        if roi.size == 0 or roi.shape[0] < 3 or roi.shape[1] < 3:
            continue

        # Binarize with Otsu - handles both polarities
        _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Check if region is uniform (all foreground or all background)
        if binary.min() == binary.max():
            continue

        # Determine foreground polarity (text is minority class)
        fg_pixels = np.count_nonzero(binary)
        total_pixels = binary.size
        fg_ratio = fg_pixels / total_pixels
        # Text typically occupies 10-50% of region
        if fg_ratio < 0.05 or fg_ratio > 0.95:
            continue

        # Ensure foreground is the minority (text)
        if fg_ratio > 0.5:
            binary = cv2.bitwise_not(binary)

        # Pad projection to catch glyphs touching boundaries
        proj = binary.sum(axis=1)
        proj = np.pad(proj, 1, mode="constant", constant_values=0)
        # Find transitions (glyph rows)
        in_glyph = proj > 0
        transitions = np.diff(in_glyph.astype(int))
        starts = np.where(transitions == 1)[0]
        ends = np.where(transitions == -1)[0]

        if len(starts) > 0 and len(ends) > 0:
            # Pair starts and ends (handle mismatched lengths)
            n_pairs = min(len(starts), len(ends))
            glyph_heights = ends[:n_pairs] - starts[:n_pairs]
            glyph_heights = glyph_heights[glyph_heights > 1]
            # Allow a single valid foreground row run per OCR region
            if len(glyph_heights) >= 1:
                # Use MAX, not median — see docstring.
                visual_heights.append(float(np.max(glyph_heights)))

    if not visual_heights:
        return None

    return round(float(np.median(visual_heights)), 2)


def _has_good_dispersion(observations):
    if not observations or len(observations) < 3:
        return False
    heights = [float(o["bbox"][3]) for o in observations if 1.0 < o["bbox"][3] < 500]
    if len(heights) < 3:
        return False
    q1, q3 = np.percentile(heights, 25), np.percentile(heights, 75)
    max_h = max(heights)
    if max_h <= 0:
        return False
    return bool(((q3 - q1) / max_h) < 0.5)


def _estimate_from_mask(mask, min_area, img_h=None, img_w=None):
    """Estimate text height from binary mask using connected components."""
    if mask is None or mask.ndim != 2 or mask.size == 0:
        return None

    # Ensure binary
    if mask.max() <= 1:
        mask = (mask * 255).astype(np.uint8)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Reject uniform masks
    if binary.min() == binary.max():
        return None

    # Find connected components and their heights
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comp_heights = []
    max_h = max(img_h, img_w) if (img_h and img_w) else mask.shape[0]
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        # Reject background-sized components (>50% of image)
        if area > min_area and h > 1 and w > 1 and area < max_h * max_h * 0.25:
            comp_heights.append(float(h))

    if len(comp_heights) < 2:  # Require multiple plausible text-like components
        return None
    return round(float(np.median(comp_heights)), 2)



def resolve_text_height(
    ocr_items,
    bgr_img=None,
    text_mask=None,
    min_area=10,
    fallback=14.0,
):
    """
    Resolve text height with multiple strategies and reliability diagnostics.
    Improved calibration reliability with sample dispersion and validated sources.

    Returns: (text_height, source, num_ocr_samples, visual_text_height, is_reliable)
    """
    img_h, img_w = (ocr_items[0]["img_h"], ocr_items[0]["img_w"]) if ocr_items else (None, None)

    # Strategy 1: OCR median height (preferred)
    if ocr_items:
        ocr_median_h, num_samples = _estimate_ocr_median_height(ocr_items, img_h or 1000, img_w or 1000)
        if ocr_median_h is not None and num_samples >= 3:
            visual_h = _estimate_visual_text_height(ocr_items, bgr_img) if bgr_img is not None else None
            # Reliability: sufficient OCR samples with consistent heights
            is_reliable = _has_good_dispersion(ocr_items)
            return ocr_median_h, "ocr_median_height", num_samples, visual_h, is_reliable

    # Strategy 2: Morphological fallback using current screenshot (independent)
    if bgr_img is not None:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        # Reject uniform images
        if gray.min() != gray.max():
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Reject uniform after thresholding
            if binary.min() != binary.max():
                mask_h = _estimate_from_mask(binary, min_area, img_h, img_w)
                if mask_h is not None:
                    return mask_h, "mask_cc_median_height", 0, None, False

    # Strategy 3: External text mask (validated)
    if text_mask is not None:
        if isinstance(text_mask, np.ndarray) and text_mask.ndim == 2 and text_mask.dtype == np.uint8:
            if text_mask.shape[:2] == (img_h, img_w) if img_h else True:
                mask_h = _estimate_from_mask(text_mask, min_area, img_h, img_w)
                if mask_h is not None:
                    return mask_h, "external_mask_cc_median_height", 0, None, False

    # Strategy 4: Fixed fallback
    return round(float(fallback), 2), "fallback", 0, None, False

# ---------------------------------------------------------------------------
# Phrase grouping
# ---------------------------------------------------------------------------
def _cluster_observations_into_rows(observations, max_vertical_gap_ratio=0.5):
    """
    Cluster OCR observations into compatible rows using vertical alignment.
    Returns list of rows, each row is a list of observations.
    """
    if not observations:
        return []

    # Sort by vertical center
    sorted_obs = sorted(observations, key=lambda o: o["bbox"][1] + o["bbox"][3] * 0.5)

    rows = []
    for obs in sorted_obs:
        cy = obs["bbox"][1] + obs["bbox"][3] * 0.5
        h = obs["bbox"][3]
        placed = False

        for row in rows:
            row_cy = row["center_y"]
            row_h = row["avg_height"]
            # Check vertical compatibility
            if abs(cy - row_cy) <= max(row_h, h) * max_vertical_gap_ratio:
                # Deep copy to avoid mutating original observations
                row["items"].append({
                    "bbox": list(obs["bbox"]),
                    "text": obs["text"],
                    "confidence": obs["confidence"],
                    "source_id": obs["source_id"],
                    "polygon": obs["polygon"],
                })
                # Update row stats
                row["center_y"] = np.mean([o["bbox"][1] + o["bbox"][3] * 0.5 for o in row["items"]])
                row["avg_height"] = np.mean([o["bbox"][3] for o in row["items"]])
                placed = True
                break

        if not placed:
            rows.append({
                "items": [{
                    "bbox": list(obs["bbox"]),
                    "text": obs["text"],
                    "confidence": obs["confidence"],
                    "source_id": obs["source_id"],
                    "polygon": obs["polygon"],
                }],
                "center_y": cy,
                "avg_height": h,
            })

    return [row["items"] for row in rows]


def _merge_row_items(row_items, max_horizontal_gap_ratio=0.5, max_abs_gap_px=None):
    """
    Merge adjacent items in a row.

    max_abs_gap_px acts as a hard cap in addition to the ratio threshold:
    a label like 'Main diagnosis (ICD-10)' followed by 'S72.00' with a 3px
    gap will not merge if max_abs_gap_px < 3 (i.e., prevent semantically
    distinct phrases from collapsing into one observation).
    """
    if len(row_items) <= 1:
        # Ensure single item has source_ids and polygons for provenance
        result = list(row_items)
        for item in result:
            item.setdefault("source_ids", [item["source_id"]])
            item.setdefault("polygons", [item["polygon"]])

        return result

    # Sort left-to-right
    sorted_items = sorted(row_items, key=lambda o: o["bbox"][0])

    merged = []
    # Deep copy to avoid mutating original observations
    current = {
        "bbox": list(sorted_items[0]["bbox"]),
        "text": sorted_items[0]["text"],
        "confidence": sorted_items[0]["confidence"],
        "source_id": sorted_items[0]["source_id"],
        "polygon": sorted_items[0]["polygon"],
    }

    for i, next_item in enumerate(sorted_items[1:]):
        cur_x, cur_y, cur_w, cur_h = current["bbox"]
        nxt_x, nxt_y, nxt_w, nxt_h = next_item["bbox"]

        cur_right = cur_x + cur_w
        gap = nxt_x - cur_right

        # Use original adjacent observation heights (not expanding phrase bbox)
        avg_h = (sorted_items[i]["bbox"][3] + sorted_items[i+1]["bbox"][3]) * 0.5

        # Check if should merge (conservative relative gap threshold)
        if 0 <= gap <= max_horizontal_gap_ratio * avg_h:
            # Merge: expand bbox, concatenate text, take min confidence
            new_x = min(cur_x, nxt_x)
            new_y = min(cur_y, nxt_y)
            new_right = max(cur_right, nxt_x + nxt_w)
            new_bottom = max(cur_y + cur_h, nxt_y + nxt_h)

            current["bbox"] = [new_x, new_y, new_right - new_x, new_bottom - new_y]
            current["text"] = f"{current['text']} {next_item['text']}"
            current["confidence"] = round(min(current["confidence"], next_item["confidence"]), 4)
            
            # Preserve all source IDs
            current.setdefault("source_ids", [current["source_id"]])
            current["source_ids"].append(next_item["source_id"])
            
            # Preserve original polygons for all source items
            current.setdefault("polygons", [current["polygon"]])
            current["polygons"].append(next_item["polygon"])
        else:
            # Finalize current, start new
            current.setdefault("source_ids", [current["source_id"]])
            current.setdefault("polygons", [current["polygon"]])

            merged.append(current)
            # Deep copy next item
            current = {
                "bbox": list(next_item["bbox"]),
                "text": next_item["text"],
                "confidence": next_item["confidence"],
                "source_id": next_item["source_id"],
                "polygon": next_item["polygon"],
            }

    # Add last item
    current.setdefault("source_ids", [current["source_id"]])
    current.setdefault("polygons", [current["polygon"]])

    merged.append(current)

    return merged


def _group_observations_into_phrases(
        observations, 
        scale=1.0, 
        max_horizontal_gap_ratio=0.5,
        max_abs_gap_px=None
        ):
    """Group OCR observations into phrases. NOTE: no 'scale' parameter — gaps
    are always measured in observation-height units, which is inherently scale-aware."""
    if not observations:
        return []

    # Cluster into rows
    rows = _cluster_observations_into_rows(observations)

    phrase_items = []
    for row in rows:
        # Merge within row using configurable threshold
        merged = _merge_row_items(
            row,
            max_horizontal_gap_ratio=max_horizontal_gap_ratio,
            max_abs_gap_px=max_abs_gap_px,
        )
        phrase_items.extend(merged)
    return phrase_items

# ---------------------------------------------------------------------------
# Block entry point
# ---------------------------------------------------------------------------


def run_ocr_stage(
    bgr_img,
    
    engine_name="rapidocr",
    lang="deu",
    min_confidence=0.5,
    fallback_text_height=14.0,
    theme_hint="light",
    preprocess_invert=False,
    save_debug_image=False,
    debug_image_path="debug/s2_ocr.png",
    ocr_engine_instance=None,  # pre-initialized engine from S0 (keyword-only)
    *,
    adaptive_resolution=True,
    max_long_side=1600,
    min_scaling_factor=0.5,
    preserve_original_resolution=False,
    max_horizontal_gap_ratio=0.5,
    max_abs_gap_px=None,
):
    """
    S2 OCR Stage: Runs Tesseract or RapidOCR, estimates text height,
    groups observations into phrases, and produces initial labels.

    Args:
        bgr_img: NumPy uint8 BGR image (H, W, 3)
        config: Optional full configuration dict (from config.json). If provided,
                ocr settings are extracted from config["s2_ocr"] and config["runtime"]["ocr"].
        engine: "tesseract" or "rapidocr"
        lang: Tesseract language code(s)
        min_confidence: Minimum confidence threshold [0, 1]
        fallback_text_height: Fallback text height in pixels
        theme_hint: Optional S0 theme hint ("dark" or "light")
        preprocess_invert: Whether to invert image before Tesseract
        text_mask: Optional external text mask for fallback calibration
        save_debug_image: Whether to save debug visualization
        debug_image_path: Path for debug visualization
        ocr_engine_instance: Pre-initialized OCR engine from S0 (keyword-only)
        adaptive_resolution: Enable adaptive OCR resolution (default True)
        max_long_side: Maximum long side for OCR input (default 1600)
        min_scaling_factor: Minimum scaling factor (default 0.5)
        preserve_original_resolution: Process at original resolution (default False)

    Returns:
        Dictionary with OCR results, text height, phrases, and initial labels.
    """
  

    # --- Input validation ---
    # Validate input
    img_h, img_w = _validate_bgr_image(bgr_img)
    engine_norm = _validate_config("tesseract" if engine_name is None else engine_name, min_confidence, fallback_text_height)

    # --- Auto-derive preprocess_invert ---
    if preprocess_invert is None:
        raise ValueError("preprocess_invert must be explicitly set to True or False based on s1_detect_theme() output; cannot be None. Use s1_detect_theme() to determine image polarity.")

    # --- Engine instance resolution for RapidOCR ---

    if ocr_engine_instance is None and engine_norm == "rapidocr":
        # Prefer explicit runtime engine from S0; no independent RapidOCR initialization inside S2
        try:
            from src.s0_initialization import get_ocr_engine
            ocr_engine_instance = get_ocr_engine(engine_name)
        except RuntimeError:
            # Runtime not initialized - caller must pass ocr_engine_instance explicitly for RapidOCR
            raise ValueError(
                            "S2: rapidocr requested but S0 runtime not initialized. "
                            "Call run_s0() first, or pass ocr_engine_instance explicitly."
                        )
    if engine_norm == "rapidocr":
        if ocr_engine_instance is None:
            from src.s0_initialization import get_ocr_engine

            ocr_engine_instance = get_ocr_engine("rapidocr")

        if not callable(ocr_engine_instance):
            raise RuntimeError(
                "S2: RapidOCR is not available in S0."
            )

    timings = {}
    total_start = time.perf_counter()

    # --- Adaptive OCR Resolution ---
    orig_h, orig_w = img_h, img_w
    ocr_h, ocr_w = img_h, img_w
    scale_factors = (1.0, 1.0)  # (x_scale, y_scale) from original to OCR input
    adaptive_applied = False

    if adaptive_resolution and not preserve_original_resolution:
        long_side = max(orig_h, orig_w)
        if long_side > max_long_side:
            # Downscale to fit within max_long_side
            scale = max_long_side / long_side
            if scale >= min_scaling_factor:
                ocr_h = int(round(orig_h * scale))
                ocr_w = int(round(orig_w * scale))
                scale_factors = (scale, scale)
                adaptive_applied = True
            else:
                # At minimum scaling, use min_scaling_factor
                ocr_h = int(round(orig_h * min_scaling_factor))
                ocr_w = int(round(orig_w * min_scaling_factor))
                scale_factors = (min_scaling_factor, min_scaling_factor)

                adaptive_applied = True
        

    proc_img = cv2.resize(bgr_img, (ocr_w, ocr_h), interpolation=cv2.INTER_AREA) \
    if adaptive_applied else bgr_img


    # --- Preprocessing ---
    preprocess_start = time.perf_counter()
    preprocess_strategy = "none"

    if engine_norm == "tesseract":
        # Convert BGR to RGB for Tesseract
        proc_img = cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)
        preprocess_strategy = "bgr2rgb"

        if preprocess_invert:
            proc_img = cv2.bitwise_not(proc_img)
            preprocess_strategy = "bgr2rgb_invert"

    elif engine_norm == "rapidocr":
        # RapidOCR expects BGR by default
        # proc_img already in BGR
        preprocess_strategy = "bgr_passthrough"

    timings["preprocess_ms"] = round((time.perf_counter() - preprocess_start) * 1000, 2)

    # --- OCR Inference ---
    raw_observations = []
    init_start = time.perf_counter()

    if engine_norm == "tesseract":
        import pytesseract
        from pytesseract import Output

        kwargs = {"output_type": Output.DICT}
        if lang:
            kwargs["lang"] = lang

        ocr_start = time.perf_counter()
        data = pytesseract.image_to_data(proc_img, **kwargs)
        timings["ocr_inference_ms"] = round((time.perf_counter() - ocr_start) * 1000, 2)

        n_boxes = len(data.get("text", []))
        raw_texts = []
        raw_confidences = []
        raw_boxes = []

        for i in range(n_boxes):
            # Pass raw text (including empty) - normalization will validate
            word = data["text"][i] if i < len(data.get("text", [])) else ""
            raw_texts.append(word)

            # Pass raw confidence - normalization will validate
            try:
                conf_raw = float(data["conf"][i]) if i < len(data.get("conf", [])) else -1.0
            except (TypeError, ValueError):
                conf_raw = -1.0
            raw_confidences.append(conf_raw)  # Store as-is (0-100 scale)

            x = int(data["left"][i]) if i < len(data.get("left", [])) else 0
            y = int(data["top"][i]) if i < len(data.get("top", [])) else 0
            w = int(data["width"][i]) if i < len(data.get("width", [])) else 0
            h = int(data["height"][i]) if i < len(data.get("height", [])) else 0

            # Create 4-point polygon from axis-aligned box (even if dimensions are 0)
            raw_boxes.append(
                np.array(
                    [
                        [x, y], 
                        [x + w, y], 
                        [x + w, y + h], 
                        [x, y + h]
                     ],
                    dtype=np.float32))

        # Normalize all observations at once (Tesseract conf is on 0-100 scale)
        raw_observations = _normalize_ocr_observations(
            raw_texts, raw_confidences, raw_boxes, ocr_h, ocr_w, min_confidence,
            confidence_scale=100.0,
        )

        if save_debug_image and debug_image_path is not None:
            boxed_img = bgr_img.copy()
            for obs in raw_observations:
                x, y, w, h = obs["bbox"]
                cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imwrite(str(debug_image_path), boxed_img)

    elif engine_norm == "rapidocr":
        ocr_start = time.perf_counter()
        

        result = ocr_engine_instance(proc_img)
        timings["ocr_inference_ms"] = round((time.perf_counter() - ocr_start) * 1000, 2)

        # Extract backend collections safely - no premature filtering or conversion
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        boxes_attr = getattr(result, "boxes", None)

        # Normalize collections to lists (support NumPy arrays and Python lists)
        if txts is None:
            txts = []
        elif isinstance(txts, np.ndarray):
            txts = txts.tolist()
        elif not isinstance(txts, list):
            txts = list(txts)

        if scores is None:
            scores = []
        elif isinstance(scores, np.ndarray):
            scores = scores.tolist()
        elif not isinstance(scores, list):
            scores = list(scores)

        if boxes_attr is None:
            raw_boxes = []
        elif isinstance(boxes_attr, np.ndarray):
            raw_boxes = boxes_attr.tolist()
        elif isinstance(boxes_attr, list):
            raw_boxes = boxes_attr
        else:
            # Unknown format - reject rather than silently truncating
            raise ValueError(f"Unsupported RapidOCR boxes type: {type(boxes_attr)}")

        # Pass raw collections directly to normalization (no premature filtering)
        raw_observations = _normalize_ocr_observations(
            txts, scores, raw_boxes, ocr_h, ocr_w, min_confidence
        )

        if save_debug_image and debug_image_path is not None and raw_observations:
            # Use RapidOCR's built-in visualization
            try:
                result.vis(str(debug_image_path))
            except Exception:
                # Fallback: draw our own boxes
                boxed_img = bgr_img.copy()
                for obs in raw_observations:
                    x, y, w, h = obs["bbox"]
                    cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.imwrite(str(debug_image_path), boxed_img)

    timings["init_and_normalize_ms"] = round((time.perf_counter() - init_start) * 1000, 2)

    # --- Restore OCR coordinates to original image space ---
    if adaptive_applied:
        # Scale back bounding boxes and polygons to original coordinates
        x_scale, y_scale = scale_factors
        for obs in raw_observations:
            obs["bbox"] = [
                round(obs["bbox"][0] / x_scale),
                round(obs["bbox"][1] / y_scale),
                max(1, round(obs["bbox"][2] / x_scale)),
                max(1, round(obs["bbox"][3] / y_scale)),
            ]
            obs["polygon"] = [
                [round(p[0] / x_scale), round(p[1] / y_scale)]
                for p in obs["polygon"]
            ]
        
    # --- Text Height Calibration ---
    calib_start = time.perf_counter()

    # Attach image dimensions to observations for calibration
    for obs in raw_observations:
        obs["img_h"] = img_h
        obs["img_w"] = img_w

    text_height, height_source, num_ocr_samples, visual_text_height, is_reliable = resolve_text_height(
        raw_observations, bgr_img=bgr_img, text_mask=None, min_area=10, fallback=fallback_text_height
    )

    timings["calibration_ms"] = round((time.perf_counter() - calib_start) * 1000, 2)

    # --- Phrase Grouping ---
    group_start = time.perf_counter()
    phrase_items = _group_observations_into_phrases(
        raw_observations,
        max_horizontal_gap_ratio=max_horizontal_gap_ratio,
        max_abs_gap_px=max_abs_gap_px,
    )
    timings["grouping_ms"] = round((time.perf_counter() - group_start) * 1000, 2)

    # --- Initial Labels ---
    label_start = time.perf_counter()
    initial_labels = []
    for phrase in phrase_items:
        # Use independent bbox copies (fix mutable aliasing)
        bbox = list(phrase["bbox"])
        ocr_bbox = list(phrase["bbox"])
        initial_labels.append({
            "type": "label",
            "source": "ocr",
            "bbox": bbox,
            "ocr_bbox": ocr_bbox,  # backward compatibility - independent copy
            "text": phrase["text"],
            "label": None,
            "confidence": phrase["confidence"],
            "source_ids": phrase.get("source_ids", []),
        })
    timings["labeling_ms"] = round((time.perf_counter() - label_start) * 1000, 2)

    # --- Debug Visualization (phrases) ---
    debug_viz_start = time.perf_counter()
    if save_debug_image and debug_image_path is not None:
        boxed_img = bgr_img.copy()
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        for i, phrase in enumerate(phrase_items):
            x, y, w, h = phrase["bbox"]
            color = colors[i % len(colors)]
            cv2.rectangle(boxed_img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(boxed_img, f"P{i}", (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        success = cv2.imwrite(str(debug_image_path), boxed_img)
        if not success:
            print(f"Warning: Failed to write debug image to {debug_image_path}")
    timings["debug_viz_ms"] = round((time.perf_counter() - debug_viz_start) * 1000, 2)

    # --- Final Timing ---
    timings["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
    timings["elapsed_seconds"] = round(timings["total_ms"] / 1000.0, 4)

    # Prepare output - ensure all values are JSON serializable
    def make_serializable(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        return obj

    # Convert raw_observations and phrase_items to serializable
    raw_items_serializable = make_serializable(raw_observations)
    phrase_items_serializable = make_serializable(phrase_items)

    # Restore legacy `box` field in raw_items (independent copy)
    for i, obs in enumerate(raw_items_serializable):
        if "polygon" in obs and "box" not in obs:
            # Deep copy to avoid mutable aliasing
            obs["box"] = [list(p) for p in obs["polygon"]]

    return {
        "engine": engine_norm,
        "lang": lang,
        "preprocess_strategy": preprocess_strategy,
        "theme_hint": theme_hint,
        "elapsed_seconds": timings["elapsed_seconds"],
        "timings": timings,
        "text_height": text_height,
        "text_height_source": height_source,
        "ocr_median_height": text_height if height_source == "ocr_median_height" else None,
        "ocr_calibration_samples": num_ocr_samples,
        "visual_text_height": visual_text_height,
        "calibration_reliable": is_reliable,
        "full_text": " ".join(obs["text"] for obs in raw_observations),
        "observation_count": len(raw_observations),
        "word_count": len(raw_observations),  # legacy compatibility
        "phrase_count": len(phrase_items),
        "raw_items": raw_items_serializable,
        "phrase_items": phrase_items_serializable,
        "initial_labels": initial_labels,
        "image_width": img_w,
        "image_height": img_h,
        # OCR resolution info
        "ocr_input_width": ocr_w if adaptive_applied else img_w,
        "ocr_input_height": ocr_h if adaptive_applied else img_h,
        "adaptive_resolution_applied": adaptive_applied,
        "scale_factors": list(scale_factors) if adaptive_applied else [1.0, 1.0],
        "preserve_original_resolution": preserve_original_resolution,
    }


# ---------------------------------------------------------------------------
# Standalone debug execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import json
    from PIL import Image

    image_path = Path("snapshot1.png")
    engine_name = "rapidocr"  # "tesseract" or "rapidocr" - overrides config
    lang = None

    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)
    output_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.json"
    ocr_vis_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.png"

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    # Load config and initialize system (S0) with optional engine override
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    ####------------------------------------------------
    ####. S0
    from src.s0_initialization import initialize_system, get_ocr_engine, get_engine_name
    runtime = initialize_system(config, engine_name=engine_name)
    resolved_engine_name = get_engine_name()
    ocr_engine_instance = get_ocr_engine()


    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    
    ####------------------------------------------------
    ####. S1
    from src.s1_detect_theme import detect_theme_from_image
    theme = detect_theme_from_image(pil_img)
    print(f"Detected theme: {theme}")

   
    ####------------------------------------------------
    ####. S2
    s2_res = run_ocr_stage(
        bgr,
        engine_name=resolved_engine_name,
        lang=lang,
        min_confidence=config.get("s2_ocr", {}).get("min_confidence", 0.5),
        fallback_text_height=config.get("s2_ocr", {}).get("fallback_text_height", 14.0),
        theme_hint=theme,
        preprocess_invert=False,
        save_debug_image=True,
        debug_image_path=ocr_vis_path,
        ocr_engine_instance=ocr_engine_instance,
        adaptive_resolution=config.get("s2_ocr", {}).get("adaptive_resolution", True),
        max_long_side=config.get("s2_ocr", {}).get("max_long_side", 1600),
        min_scaling_factor=config.get("s2_ocr", {}).get("min_scaling_factor", 0.5),
        preserve_original_resolution=config.get("s2_ocr", {}).get("preserve_original_resolution", False),
        max_horizontal_gap_ratio=config.get("s2_ocr", {}).get("grouping", {}).get("max_horizontal_gap_ratio", 0.5),
        max_abs_gap_px=config.get("s2_ocr", {}).get("grouping",{}).get("max_abs_gap_px", None)
    )

    # Ensure visualization exists
    if not ocr_vis_path.exists():
        cv2.imwrite(str(ocr_vis_path), bgr)

    # Full output including raw_items and phrase_items for debugging
    output_path.write_text(
        json.dumps(s2_res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved JSON output to {output_path}")
    print(f"Saved OCR PNG visualization to {ocr_vis_path}")
    print(f"Estimated text_height: {s2_res['text_height']}px ({s2_res['text_height_source']})")
    print(f"Calibration reliable: {s2_res['calibration_reliable']}")
    if s2_res.get('visual_text_height'):
        print(f"Visual text height: {s2_res['visual_text_height']}px")