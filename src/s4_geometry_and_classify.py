"""S4 entry point: run stage 4 standalone for debugging with S0 initialization and S2 OCR."""

from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image

from src.s4_modules.s4_classify import run_geometry_and_classify
from src.s4_modules.s4_visualize import save_classified_visualization
from src.s0_initialization import initialize_system

if __name__ == "__main__":
    import sys

    image_path = Path("snapshot1.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    s3_border_path = debug_dir / f"s3_{stem}_borders.png"
    s3_json_path = debug_dir / f"s3_{stem}.json"
    s1_json_path = debug_dir / f"s1_{stem}.json"

    # Engine selection: "rapidocr" or "tesseract"
    ocr_engine = "tesseract"
    s2_json_path = debug_dir / f"s2_ocr_{ocr_engine}_{stem}.json"

    output_path = debug_dir / f"s4_{stem}.json"
    candidates_vis_path = debug_dir / f"s4_{stem}_candidates.png"
    classified_vis_path = debug_dir / f"s4_{stem}_classified.png"

    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    if not s3_border_path.exists():
        raise SystemExit(f"S3 border image not found: {s3_border_path}")

    # Load config and initialize system with selected OCR engine
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Override engine in config for S0 initialization
    config_copy = dict(config)
    config_copy["runtime"] = dict(config.get("runtime", {}))
    config_copy["runtime"]["ocr"] = dict(config["runtime"].get("ocr", {}))
    config_copy["runtime"]["ocr"]["engine"] = ocr_engine

    runtime = initialize_system(config_copy)
    resolved_engine = runtime["engine_name"]
    if resolved_engine != ocr_engine:
        raise SystemExit(
            f"Engine mismatch: requested {ocr_engine}, got {resolved_engine}"
        )

    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    border_img = cv2.imread(str(s3_border_path), cv2.IMREAD_GRAYSCALE)
    if border_img is None:
        raise SystemExit(f"Failed to load border image: {s3_border_path}")

    s3_data = (
        json.loads(s3_json_path.read_text(encoding="utf-8"))
        if s3_json_path.exists()
        else {}
    )
    s1_data = (
        json.loads(s1_json_path.read_text(encoding="utf-8"))
        if s1_json_path.exists()
        else {}
    )

    # Load S2 OCR data - required, not optional
    if not s2_json_path.exists():
        raise SystemExit(
            f"S2 OCR data not found for engine '{ocr_engine}': {s2_json_path}. Run S2 standalone first."
        )
    s2_data = json.loads(s2_json_path.read_text(encoding="utf-8"))

    # Validate engine matches
    s2_engine = s2_data.get("engine")
    if s2_engine != ocr_engine:
        raise SystemExit(
            f"Engine mismatch in S2 data: expected {ocr_engine}, got {s2_engine}"
        )

    # Validate dimensions
    img_h, img_w = bgr.shape[:2]
    if s2_data.get("image_width") != img_w or s2_data.get("image_height") != img_h:
        raise SystemExit(
            f"Screenshot dimension mismatch: screenshot {img_w}x{img_h}, S2 data {s2_data.get('image_width')}x{s2_data.get('image_height')}"
        )

    # Extract required OCR data
    raw_items = s2_data.get("raw_items", [])
    phrase_items = s2_data.get("phrase_items", [])
    initial_labels = s2_data.get("initial_labels", [])
    text_height = s2_data.get("text_height")
    visual_text_height = s2_data.get("visual_text_height")
    ocr_calibration_samples = s2_data.get("ocr_calibration_samples")
    calibration_reliable = s2_data.get("calibration_reliable")

    if not raw_items and not phrase_items and not initial_labels:
        raise SystemExit("S2 OCR data contains no observations, phrases, or labels")

    s4_res = run_geometry_and_classify(
        bgr,
        border_img=border_img,
        initial_labels=initial_labels,
        raw_ocr_items=raw_items,
        phrase_items=phrase_items,
        detected_theme=s1_data.get("detected_theme", "light"),
        text_height=float(text_height or 14.0),
        visual_text_height=visual_text_height,
        calibration_reliable=calibration_reliable,
        geometry_config=config.get("s4_geometry", {}),
    )

    # Add OCR diagnostics to S4 result
    s4_res["ocr_engine"] = ocr_engine
    s4_res["ocr_observation_count"] = len(raw_items)
    s4_res["ocr_phrase_count"] = len(phrase_items)
    s4_res["ocr_initial_label_count"] = len(initial_labels)
    s4_res["text_height"] = text_height
    s4_res["visual_text_height"] = visual_text_height
    s4_res["ocr_calibration_samples"] = ocr_calibration_samples
    s4_res["s2_calibration_reliable"] = calibration_reliable

    # Candidates debug view
    cand_vis = bgr.copy()
    for c in s4_res.get("candidates", []):
        cx, cy, cw, ch = [int(v) for v in c["bbox"]]
        cv2.rectangle(cand_vis, (cx, cy), (cx + cw, cy + ch), (0, 255, 255), 1)
        cv2.putText(
            cand_vis,
            c.get("type", "cand"),
            (cx, max(12, cy - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(candidates_vis_path), cand_vis)

    save_classified_visualization(bgr, s4_res["elements"], classified_vis_path)
    output_path.write_text(
        json.dumps(s4_res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved JSON to {output_path}")
    print(
        f"OCR engine: {ocr_engine}, observations: {len(raw_items)}, phrases: {len(phrase_items)}, labels: {len(initial_labels)}"
    )
