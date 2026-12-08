"""S4 entry point: run stage 4 standalone for debugging with S0 initialization and S2 OCR."""

from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image

from src.s4_modules.s4_classify import run_geometry_and_classify
from src.s4_modules.s4_visualize import save_classified_visualization

def save_candidates_visualization(bgr, canditates, candidates_vis_path):
    # Candidates debug view
    cand_vis = bgr.copy()
    for c in canditates:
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

def save_tables_visualization(bgr, elements, table_vis_path):
    """Draw table overlays from the S4 elements list."""
    table_vis = bgr.copy()
    tables = [el for el in elements if el.get("type") == "table"]
    for table in tables:
        bbox = table.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = [int(v) for v in bbox]
        # Draw table outer border
        cv2.rectangle(table_vis, (x, y), (x + w, y + h), (0, 128, 255), 3)
        # Draw table evidence info
        evidence = table.get("classification_evidence", {})
        table_info = evidence.get("table", {})
        row_ys = table_info.get("row_ys_est", [])
        col_xs = table_info.get("col_xs_est", [])
        phrase_count = table_info.get("phrase_count", 0)
        label = f"Table: {len(row_ys)} rows x {len(col_xs)} cols, {phrase_count} phrases"
        cv2.putText(
            table_vis,
            label,
            (x, max(12, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 128, 255),
            1,
            cv2.LINE_AA,
        )
        # Draw row lines
        for ry in row_ys:
            ry_int = int(ry)
            cv2.line(table_vis, (x, ry_int), (x + w, ry_int), (0, 128, 255), 1)
        # Draw column lines
        for cx in col_xs:
            cx_int = int(cx)
            cv2.line(table_vis, (cx_int, y), (cx_int, y + h), (0, 128, 255), 1)
    cv2.imwrite(str(table_vis_path), table_vis)

def run_s4_geo_and_classify(
        bgr, 
        s0_data,
        s1_data,
        s2_data,
        s3_border_output,
        config,                       # ← required now
        debug_dir=None,               # ← optional
        output_path=None,             # ← optional
        save_debug_images=False,
        ) -> dict :
    """
    Run S4 standalone for debugging, using S0 initialization and S2 OCR data.

    Args:
        image_path (Path): Path to the input image.
        debug_dir (Path): Directory containing debug files from previous stages.
        config (dict): Configuration dictionary loaded from config.json.

    Returns:
        dict: The result of the S4 processing, including classified elements.
    """

    s4_res = run_geometry_and_classify(
            bgr,
            border_img=s3_border_output.get("border_img"),
            initial_labels= s2_data.get("initial_labels", []),
            raw_ocr_items=s2_data.get("raw_items", []),
            phrase_items=s2_data.get("phrase_items", []),
            detected_theme=s1_data.get("detected_theme", "light"),
            text_height=s2_data.get("text_height"),
            visual_text_height=s2_data.get("visual_text_height"),
            calibration_reliable=s2_data.get("calibration_reliable", False),
            geometry_config=config.get("s4_geometry", {}),
        )

    
    if save_debug_images and debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

        candidates_vis_path = debug_dir / f"s4_candidates.png"
        classified_vis_path = debug_dir / f"s4_classified.png"
        table_vis_path = debug_dir / f"s4_tables.png"
        

        save_candidates_visualization(bgr, s4_res.get("candidates", []), candidates_vis_path)
        save_classified_visualization(bgr, s4_res.get("elements", []), classified_vis_path)
        save_tables_visualization(bgr, s4_res.get("elements", []), table_vis_path)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(s4_res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved JSON to {output_path}")

    return s4_res


# ---------------------------------------------------------------------------
# Standalone debug execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    image_path = Path("snapshot7.png")
    debug_dir = Path(__file__).resolve().parent.parent / "debug" / image_path.stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem
    engine_name = "rapidocr" # "tesseract" or "rapidocr" - overrides config

    ####------------------------------------------------
    # Load config and initialize system with selected OCR engine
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
    ####. run S1
    from src.s1_detect_theme import detect_theme_from_image
    from PIL import Image

    with Image.open(image_path) as pil_img:
            bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    s1_output = detect_theme_from_image(pil_img)
    theme = s1_output.get("detected_theme")
    print(f"Detected theme: {theme}")

    ####------------------------------------------------
    ####. run S2
    from src.s2_ocr_text_height import run_ocr_stage
    
    lang = config.get("s2_ocr", {}).get("lang", "deu")
    output_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.json"
    ocr_vis_path = debug_dir / f"s2_ocr_{engine_name}_{image_path.stem}.png"
    
    s2_data = run_ocr_stage(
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

    ####------------------------------------------------
    ####. run S3
    from src.s3_pre_process import build_border_map_from_path
    borders_path = debug_dir / f"s3_{stem}_borders.png"
    text_mask_path = debug_dir / f"s3_{stem}_text_mask.png"
    output_path = debug_dir / f"s3_{stem}.json"
    
    s3_border_output = build_border_map_from_path(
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
    

    ####------------------------------------------------
    ####. run S4

    output_path = debug_dir / f"s4_{stem}.json"
    candidates_vis_path = debug_dir / f"s4_{stem}_candidates.png"
    classified_vis_path = debug_dir / f"s4_{stem}_classified.png"
    table_vis_path = debug_dir / f"s4_{stem}_tables.png"
    

    
    s4_res = run_s4_geo_and_classify(
        bgr,
        s0_data=runtime,
        s1_data=s1_output,
        s2_data=s2_data,
        s3_border_output=s3_border_output,
        config=config,               # ← NEW
        debug_dir=debug_dir,         # ← NEW
        output_path=debug_dir / f"s4_{stem}.json",   # ← NEW
        save_debug_images=True,
    )


