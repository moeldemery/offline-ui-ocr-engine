import argparse
import gc
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent

from src.s0_initialization import initialize_system, get_ocr_engine, get_engine_name
from src.s1_detect_theme import detect_theme_from_image
from src.s2_ocr_text_height import run_ocr_stage, estimate_text_height_from_ocr
from src.s3_pre_process import build_border_map_from_array
from src.s4_geometry_and_classify import (
    run_geometry_and_classify,
    save_classified_visualization,
)
from src.s5_ui_state import infer_ui_states, save_state_visualization
from src.s6_graph import build_ui_graph, draw_graph
from src.s7_output import build_structured_ui_output, save_final_visualization

CONFIG_PATH = PROJECT_DIR / "config.json"


def _load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        return json.load(config_file)


def _project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_DIR / path


def _write_stage_debug(out_dir, template, stem, payload):
    if not template:
        return
    output_path = out_dir / template.format(stem=stem)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_bgr_image(image_path):
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError("Image not found: {}".format(path))

    with Image.open(path) as pil_img:
        rgb = pil_img.convert("RGB")
        bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    return bgr


def _estimate_scale_from_resolution(width, height, scale_config):
    """
    Rough initial DPI/resolution scale relative to the configured baseline,
    clamped safely for older PCs and varied Citrix scaling.
    """
    if width <= 0 or height <= 0:
        return scale_config["fallback"]
    ratio = min(
        width / scale_config["baseline_width"],
        height / scale_config["baseline_height"],
    )
    return round(
        max(scale_config["minimum"], min(scale_config["maximum"], ratio)),
        scale_config["decimal_places"],
    )


def run_pipeline(
    image_path=None,
    output_json_path=None,
    ocr_engine=None,
    lang=None,
    theme_threshold=None,
    include_containers=None,
    save_debug=None,
    debug_dir=None,
    config=None,
):
    config = config or _load_config()
    settings = config["main"]
    theme_settings = config["s1_theme"]
    preprocessing_settings = config["s3_preprocess"]
    ocr_settings = config["s2_ocr"]
    canny_low = preprocessing_settings.get("canny_low", 50)
    canny_high = preprocessing_settings.get("canny_high", 140)
    blackhat_thresh = preprocessing_settings.get("blackhat_thresh", 48)
    generate_text_mask = preprocessing_settings.get("generate_text_mask", True)
    geometry_settings = config["s4_geometry"]
    state_settings = config["s5_state"]
    graph_settings = config.get("s6_graph", {})
    output_settings = config["s7_output"]

    vis_templates = settings.get("debug_filename_templates", {})
    json_templates = settings.get("debug_json_filename_templates", {})

    image_path = image_path or _project_path(settings["image_filename"])
    ocr_engine = ocr_engine or ocr_settings["engine"]
    if lang is None:
        lang = ocr_settings["lang"]
    if theme_threshold is None:
        theme_threshold = theme_settings["threshold"]
    if include_containers is None:
        include_containers = output_settings["include_containers"]
    if save_debug is None:
        save_debug = settings["save_debug"]

    total_start = time.perf_counter()
    src_path = Path(image_path)
    stem = src_path.stem

    out_dir = _project_path(debug_dir or settings["debug_dir"])
    if save_debug:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Load screenshot once into memory
    bgr = _load_bgr_image(src_path)
    img_h, img_w = bgr.shape[:2]
    initial_scale = _estimate_scale_from_resolution(
        img_w, img_h, preprocessing_settings["resolution_scale"]
    )

    # --- S0: System initialization (once per process) ---
    # Use the requested OCR engine for initialization
    if ocr_engine:
        config_copy = dict(config)
        config_copy["runtime"] = dict(config.get("runtime", {}))
        config_copy["runtime"]["ocr"] = dict(config["runtime"].get("ocr", {}))
        config_copy["runtime"]["ocr"]["engine"] = ocr_engine
        runtime = initialize_system(config_copy)
    else:
        runtime = initialize_system(config)
    ocr_engine_instance = get_ocr_engine()
    engine_name = get_engine_name()

    # --- S1: Theme detection ---
    with Image.open(src_path) as pil_img:
        s1_metrics = detect_theme_from_image(
            pil_img,
            threshold=theme_threshold,
            max_sample_width=theme_settings["downscaling_width"],
        )
    detected_theme = s1_metrics.get("detected_theme", "light")
    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage1"),
            stem,
            s1_metrics,
        )

    # --- S2: OCR pass (Tesseract default, RapidOCR switchable) ---
    # Pass pre-initialized OCR engine instance (only for RapidOCR)
    ocr_engine_instance_for_stage = ocr_engine_instance if engine_name == "rapidocr" else None
    s2_ocr_result = run_ocr_stage(
        bgr,
        engine=engine_name,
        lang=lang,
        min_confidence=ocr_settings["min_confidence"],
        fallback_text_height=ocr_settings["fallback_text_height"] * initial_scale,
        save_debug_image=save_debug,
        debug_image_path=(
            out_dir
            / vis_templates["stage2"].format(stem=stem, engine=ocr_engine)
        )
        if save_debug and "stage2" in vis_templates
        else None,
        ocr_engine_instance=ocr_engine_instance_for_stage,
    )
    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage2"),
            stem,
            s2_ocr_result,
        )

    estimated_text_h = s2_ocr_result.get("text_height") or estimate_text_height_from_ocr(
        s2_ocr_result.get("raw_items", []),
        fallback=ocr_settings["fallback_text_height"] * initial_scale,
    )

    # --- S3: Canny + MORPH_BLACKHAT border & text-line mask ---
    # `initial_scale` sizes the S3 text-mask kernels, distinct from the
    # geometry scale applied in S4.
    s3_result = build_border_map_from_array(
        bgr,
        scale=initial_scale,
        theme_hint=detected_theme,
        canny_low=canny_low,
        canny_high=canny_high,
        blackhat_thresh=blackhat_thresh,
        generate_text_mask=generate_text_mask,
        save_debug_images=save_debug,
        debug_prefix=(
            out_dir / vis_templates["stage3"].format(stem=stem, engine=engine_name)
        )
        if save_debug and "stage3" in vis_templates
        else None,
    )
    border_img = s3_result["border_img"]
    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage3"),
            stem,
            {
                key: value
                for key, value in s3_result.items()
                if key not in ("border_img", "text_mask")
            },
        )

    # --- S4: Geometry detection and element classification ---
    s4_result = run_geometry_and_classify(
        bgr,
        border_img,
        s2_ocr_result.get("initial_labels", []),
        phrase_items=s2_ocr_result.get("phrase_items", []),
        raw_ocr_items=s2_ocr_result.get("raw_items", []),
        detected_theme=detected_theme,
        text_height=estimated_text_h,
        geometry_config=geometry_settings,
    )
    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage4"),
            stem,
            s4_result,
        )

    del border_img
    del s3_result

    s4_elements = s4_result.get("elements", [])

    if save_debug and "stage4" in vis_templates:
        save_classified_visualization(
            bgr,
            s4_elements,
            out_dir / vis_templates["stage4"].format(stem=stem),
        )

    # --- S5: State inference (checked, filled, selected, active tab) ---
    s5_result = infer_ui_states(
        bgr,
        s4_elements,
        detected_theme=detected_theme,
        toggle_ink_threshold=state_settings["toggle_ink_threshold"],
    )
    s5_elements = s5_result.get("elements", [])
    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage5"),
            stem,
            s5_result,
        )

    if save_debug and "stage5" in vis_templates:
        save_state_visualization(
            bgr,
            s5_elements,
            out_dir / vis_templates["stage5"].format(stem=stem),
        )

    # --- S6: Spatial UI graph (anchors, parent sections, nearest neighbors) ---
    max_neighbors = int(graph_settings.get("max_neighbors", 3))
    max_distance = graph_settings.get("max_distance", "max")
    s6_graph = build_ui_graph(
        s5_elements,
        s2_ocr_result.get("initial_labels", []),
        max_neighbors=max_neighbors,
        max_distance=max_distance,
    )
    if isinstance(s6_graph, dict):
        s6_graph["width"] = img_w
        s6_graph["height"] = img_h

    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage6", "s6_{stem}_graph.json"),
            stem,
            s6_graph,
        )
        draw_graph(
            bgr,
            s6_graph,
            out_dir
            / vis_templates.get("stage6", "s6_{stem}_graph.png").format(stem=stem),
        )

    # --- S7: Final structured JSON output ---
    final_payload = build_structured_ui_output(
        elements=s5_elements,
        width=img_w,
        height=img_h,
        detected_theme=detected_theme,
        ocr_engine=s2_ocr_result.get("engine"),
        text_height=estimated_text_h,
        include_containers=include_containers,
        graph=s6_graph,
    )

    if save_debug:
        _write_stage_debug(
            out_dir,
            json_templates.get("stage7", "s7_{stem}.json"),
            stem,
            final_payload,
        )
        save_final_visualization(
            bgr,
            final_payload["elements"],
            out_dir
            / vis_templates.get("stage7", "s7_{stem}_final.png").format(stem=stem),
        )

    elapsed_total = round(time.perf_counter() - total_start, 4)
    final_payload["pipeline"] = {
        "source_image": str(src_path),
        "elapsed_seconds": elapsed_total,
        "ocr_elapsed_seconds": s2_ocr_result.get("elapsed_seconds"),
        "initial_scale": initial_scale,
        "theme_metrics": {
            "median_luma": s1_metrics.get("median_luma"),
            "mean_luma": s1_metrics.get("mean_luma"),
            "threshold": s1_metrics.get("threshold"),
        },
    }

    target_json = (
        Path(output_json_path)
        if output_json_path
        else _project_path(settings["output_dir"])
        / settings["output_filename_template"].format(stem=stem)
    )
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Clean up large arrays between runs
    del bgr
    gc.collect()

    return final_payload, target_json


def _parse_args(config):
    settings = config["main"]
    ocr_settings = config["s2_ocr"]
    theme_settings = config["s1_theme"]
    output_settings = config["s7_output"]
    parser = argparse.ArgumentParser(
        description="Local offline UI element detector for Citrix screenshots (S0-S7)."
    )
    parser.add_argument("image", nargs="?", default=None, help="Path to screenshot")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output JSON path (default uses the configured output directory and filename template)",
    )
    parser.add_argument(
        "--engine",
        "-e",
        default=ocr_settings["engine"],
        choices=ocr_settings["engines"],
        help="OCR engine to use",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=ocr_settings["lang"],
        help="Tesseract language code(s), e.g. 'eng', 'deu', or 'eng+deu'",
    )
    parser.add_argument(
        "--theme-threshold",
        type=int,
        default=theme_settings["threshold"],
        help="Median luma threshold for light/dark theme detection",
    )
    containers_group = parser.add_mutually_exclusive_group()
    containers_group.add_argument(
        "--include-containers",
        dest="include_containers",
        action="store_true",
        help="Include panel/group_box elements in final elements list",
    )
    containers_group.add_argument(
        "--exclude-containers",
        dest="include_containers",
        action="store_false",
        help="Exclude panel/group_box elements from final elements list",
    )
    parser.set_defaults(include_containers=output_settings["include_containers"])

    debug_group = parser.add_mutually_exclusive_group()
    debug_group.add_argument(
        "--save-debug",
        dest="save_debug",
        action="store_true",
        help="Save per-stage debug images",
    )
    debug_group.add_argument(
        "--no-save-debug",
        dest="save_debug",
        action="store_false",
        help="Do not save per-stage debug images",
    )
    parser.set_defaults(save_debug=settings["save_debug"])
    return parser.parse_args()


if __name__ == "__main__":
    config = _load_config()
    args = _parse_args(config)
    payload, out_file = run_pipeline(
        image_path=args.image,
        output_json_path=args.output,
        ocr_engine=args.engine,
        lang=args.lang,
        theme_threshold=args.theme_threshold,
        include_containers=args.include_containers,
        save_debug=args.save_debug,
        config=config,
    )
    print("Done in {}s -> {}".format(payload["pipeline"]["elapsed_seconds"], out_file))
    print("Elements detected: {}".format(payload["summary"]["element_count"]))