import argparse
import gc
import json
from pathlib import Path
import time
from datetime import datetime

import cv2  # type: ignore
import numpy as np  # type: ignore
from PIL import Image  # type: ignore

PROJECT_DIR = Path(__file__).resolve().parent

from src.s0_initialization import initialize_system, get_ocr_engine, get_engine_name
from src.s1_detect_theme import detect_theme_from_image
from src.s2_ocr_text_height import run_ocr_stage
from src.s3_pre_process import build_border_map_from_array
from src.s4_modules.s4_classify import run_geometry_and_classify
from src.s4_modules.s4_visualize import save_classified_visualization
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


def _validating_image_paths(settings):
    image_paths = settings.get("image_filenames")
    if image_paths is None:
        image_filename = settings.get("image_filename")
        image_paths = [image_filename] if image_filename else []
    if not isinstance(image_paths, list) or not image_paths:
        raise ValueError("main.image_filenames must be a non-empty list")
    if any(
        not isinstance(image_path, (str, Path)) or not str(image_path).strip()
        for image_path in image_paths
    ):
        raise ValueError("main.image_filenames must contain non-empty paths")
    return [_project_path(image_path) for image_path in image_paths]


def _write_stage_debug(out_dir, template, stem, payload, run_id=None):
    if not template:
        return
    if run_id is not None:
        output_path = out_dir / template.format(stem=stem, run_id=run_id)
    else:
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


def _run_single_image_pipeline(
    image_path=None,
    output_json_path=None,
    ocr_engine=None,
    lang=None,
    theme_threshold=None,
    include_containers=None,
    save_debug=None,
    debug_dir=None,
    config=None,
    initialize_s0=True,
    image_output_folder=None,
):
    config = config or _load_config()
    conf_main = config["main"]
    conf_s0 = config["s0_init"]
    conf_s1 = config["s1_theme"]
    conf_s3 = config["s3_preprocess"]
    conf_s2 = config["s2_ocr"]
    CONST_canny_low = conf_s3.get("canny_low", 50)
    CONST_canny_high = conf_s3.get("canny_high", 140)
    CONST_blackhat_thresh = conf_s3.get("blackhat_thresh", 48)
    bool_generate_text_mask = conf_s3.get("generate_text_mask", True)
    conf_s4 = config["s4_geometry"]
    conf_s5 = config["s5_state"]
    conf_s6 = config.get("s6_graph", {})
    conf_s7 = config["s7_output"]

    filename_img_templates = conf_main.get("debug_filename_templates", {})
    filename_json_templates = conf_main.get("debug_json_filename_templates", {})

    if not image_path:
        configured_images = _validating_image_paths(conf_main)
        image_path = configured_images[0]
    # Use runtime.ocr.engine as single source of truth
    if ocr_engine is None:
        conf_s0_ocr = conf_s0.get("ocr", {})
        ocr_engine = conf_s0_ocr.get("engine", "rapidocr")
    if lang is None:
        lang = conf_s2["lang"]
    if theme_threshold is None:
        theme_threshold = conf_s1["threshold"]
    if include_containers is None:
        include_containers = conf_s7["include_containers"]
    if save_debug is None:
        save_debug = conf_main["save_debug"]

    total_start = time.perf_counter()
    src_path = Path(image_path)
    stem = src_path.stem
    image_output_folder = image_output_folder or stem

    # Generate run_id for unique debug artifact naming
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    debug_root = _project_path(debug_dir or conf_main["debug_dir"])
    out_dir = debug_root / image_output_folder
    if save_debug:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Load screenshot once into memory
    bgr = _load_bgr_image(src_path)
    img_h, img_w = bgr.shape[:2]
    


    ####################################
    # --- S0: System initialization ---
    ####################################
    
    if initialize_s0:
        runtime_dict =initialize_system(
            config,
            engine_name=ocr_engine,
            lib_dir=conf_s0.get("ocr", {}).get("lib_dir"),
        )
    ocr_engine_instance = runtime_dict.get("ocr_engine") if initialize_s0 else get_ocr_engine()
    engine_name = runtime_dict.get("engine_name") if initialize_s0 else get_engine_name()
    
    if save_debug and initialize_s0:
        _write_stage_debug(
            runtime_dict.get("init_report", {}),
        )

    ####################################
    # --- S1: Theme detection ---
    ####################################

    with Image.open(src_path) as pil_img:
        s1_metrics = detect_theme_from_image(
            pil_img,
            threshold=theme_threshold,
            max_sample_width=conf_s1["downscaling_width"],
            ambiguity_margin=conf_s1["ambiguity_margin"],
        )
    detected_theme = s1_metrics.get("detected_theme", "light")
    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage1"),
            stem,
            s1_metrics,
            run_id=run_id,
        )

    ################################################################
    # --- S2: OCR pass (Tesseract default, RapidOCR switchable) ---
    ################################################################

    # Pass pre-initialized OCR engine instance (only for RapidOCR)
    initial_scale = _estimate_scale_from_resolution(
                img_w, img_h, conf_s3["resolution_scale"]
            )

    ##########
    s2_ocr_result = run_ocr_stage(
            bgr,
            engine_name=engine_name,
            lang=lang,
            min_confidence=config.get("s2_ocr", {}).get("min_confidence", 0.5),
            fallback_text_height=config.get("s2_ocr", {}).get("fallback_text_height", 14.0),
            theme_hint=detected_theme,
            preprocess_invert=True if detected_theme == "dark" else False,
            save_debug_image=save_debug,
            debug_image_path=(
                        (
                            out_dir
                            / filename_img_templates["stage2"].format(
                                stem=stem, engine=engine_name, run_id=run_id
                            )
                        )
                        if save_debug and "stage2" in filename_img_templates
                        else None
                    ),
            ocr_engine_instance=ocr_engine_instance,
            adaptive_resolution=config.get("s2_ocr", {}).get("adaptive_resolution", True),
            max_long_side=config.get("s2_ocr", {}).get("max_long_side", 1600),
            min_scaling_factor=config.get("s2_ocr", {}).get("min_scaling_factor", 0.5),
            preserve_original_resolution=config.get("s2_ocr", {}).get("preserve_original_resolution", False),
            max_horizontal_gap_ratio=config.get("s2_ocr", {}).get("grouping", {}).get("max_horizontal_gap_ratio", 0.5),
            max_abs_gap_px=config.get("s2_ocr", {}).get("grouping", {}).get("max_abs_gap_px", None)
        )
    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage2"),
            stem,
            s2_ocr_result,
            run_id=run_id,
        )

    estimated_text_h = s2_ocr_result.get(
        "text_height"
    ) 
    
    ####################################################################
    # --- S3: Canny + MORPH_BLACKHAT border & text-line mask ---
    # `initial_scale` sizes the S3 text-mask kernels, distinct from the
    # geometry scale applied in S4.
    ####################################################################
    
    
    s3_result = build_border_map_from_array(
        bgr,
        scale=initial_scale,
        theme_hint=detected_theme,
        canny_low=CONST_canny_low,
        canny_high=CONST_canny_high,
        blackhat_thresh=CONST_blackhat_thresh,
        generate_text_mask=bool_generate_text_mask,
        save_debug_images=save_debug,
        debug_borders_path=(
            (out_dir / filename_img_templates["stage3_borders"].format(stem=stem, run_id=run_id))
            if save_debug and "stage3_borders" in filename_img_templates
            else None
        ),
        debug_text_mask_path=(
            (
                out_dir
                / filename_img_templates["stage3_text_mask"].format(stem=stem, run_id=run_id)
            )
            if save_debug and "stage3_text_mask" in filename_img_templates
            else None
        ),
    )
    border_img = s3_result["border_img"]
    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage3"),
            stem,
            {
                key: value
                for key, value in s3_result.items()
                if key not in ("border_img", "text_mask")
            },
            run_id=run_id,
        )

    ####################################################################
    # --- S4: Geometry detection and element classification ---
    # Convert to grayscale for local edge detection (used for table grid lines)
    ####################################################################
    
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s4_result = run_geometry_and_classify(
        bgr,
        border_img,
        s2_ocr_result.get("initial_labels", []),
        phrase_items=s2_ocr_result.get("phrase_items", []),
        raw_ocr_items=s2_ocr_result.get("raw_items", []),
        detected_theme=detected_theme,
        text_height=estimated_text_h,
        geometry_config=conf_s4,
        visual_text_height=s2_ocr_result.get("visual_text_height"),
        calibration_reliable=s2_ocr_result.get("calibration_reliable"),
        screenshot_img=gray,
    )
    if save_debug:
        # Make a copy without non-serializable data (numpy arrays)
        def clean_for_json(obj):
            if isinstance(obj, dict):
                return {
                    k: clean_for_json(v)
                    for k, v in obj.items()
                    if not isinstance(v, np.ndarray)
                }
            elif isinstance(obj, list):
                return [clean_for_json(item) for item in obj]
            else:
                return obj

        s4_json = clean_for_json(s4_result)
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage4"),
            stem,
            s4_json,
            run_id=run_id,
        )

    del border_img
    del s3_result

    s4_elements = s4_result.get("elements", [])
    s4_geometry_text_height = s4_result.get("geometry_text_height", estimated_text_h)

    if save_debug and "stage4_classified" in filename_img_templates:
        save_classified_visualization(
            bgr,
            s4_elements,
            out_dir
            / filename_img_templates["stage4_classified"].format(stem=stem, run_id=run_id),
        )

    if save_debug and "stage4_tables" in filename_img_templates:
        # Table-specific debug visualization
        table_vis = bgr.copy()
        tables = [el for el in s4_elements if el.get("type") == "table"]
        for table in tables:
            bbox = table.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(table_vis, (x, y), (x + w, y + h), (0, 128, 255), 3)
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
            for ry in row_ys:
                ry_int = int(ry)
                cv2.line(table_vis, (x, ry_int), (x + w, ry_int), (0, 128, 255), 1)
            for cx in col_xs:
                cx_int = int(cx)
                cv2.line(table_vis, (cx_int, y), (cx_int, y + h), (0, 128, 255), 1)
        cv2.imwrite(
            str(
                out_dir
                / filename_img_templates["stage4_tables"].format(stem=stem, run_id=run_id)
            ),
            table_vis,
        )

    # --- S5: State inference (checked, filled, selected, active tab) ---
    s5_result = infer_ui_states(
        bgr,
        s4_elements,
        detected_theme=detected_theme,
        config=config,
    )
    s5_elements = s5_result.get("elements", [])
    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage5"),
            stem,
            s5_result,
            run_id=run_id,
        )

    if save_debug and "stage5" in filename_img_templates:
        save_state_visualization(
            bgr,
            s5_elements,
            out_dir / filename_img_templates["stage5"].format(stem=stem, run_id=run_id),
        )
    
    # --- S6: Spatial UI graph (anchors, parent sections, nearest neighbors) ---
    max_neighbors = int(conf_s6.get("max_neighbors", 3))
    max_distance = conf_s6.get("max_distance", "max")
    s6_graph = build_ui_graph(
        s5_elements,
        s2_ocr_result.get("initial_labels", []),
        max_neighbors=max_neighbors,
        max_distance=max_distance,
        text_height=s4_geometry_text_height,
        hierarchy=s5_result.get("hierarchy"),
    )
    if isinstance(s6_graph, dict):
        s6_graph["width"] = img_w
        s6_graph["height"] = img_h

    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage6"),
            stem,
            s6_graph,
            run_id=run_id,
        )
        draw_graph(
            bgr,
            s6_graph,
            out_dir / filename_img_templates["stage6"].format(stem=stem, run_id=run_id),
        )
    
    # --- S7: Final structured JSON output ---
    final_payload = build_structured_ui_output(
        elements=s5_elements,
        width=img_w,
        height=img_h,
        detected_theme=detected_theme,
        ocr_engine=s2_ocr_result.get("engine"),
        text_height=estimated_text_h,
        geometry_text_height=s4_result.get("geometry_text_height"),
        include_containers=include_containers,
        graph=s6_graph,
    )

    if save_debug:
        _write_stage_debug(
            out_dir,
            filename_json_templates.get("stage7"),
            stem,
            final_payload,
            run_id=run_id,
        )
        save_final_visualization(
            bgr,
            final_payload["elements"],
            out_dir / filename_img_templates["stage7"].format(stem=stem, run_id=run_id),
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
        else _project_path(debug_dir or conf_main["output_dir"])
        / image_output_folder
        / conf_main["output_filename_template"].format(stem=stem)
    )
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Clean up large arrays between runs
    del bgr
    gc.collect()

    return final_payload, target_json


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
    return _run_single_image_pipeline(
        image_path=image_path,
        output_json_path=output_json_path,
        ocr_engine=ocr_engine,
        lang=lang,
        theme_threshold=theme_threshold,
        include_containers=include_containers,
        save_debug=save_debug,
        debug_dir=debug_dir,
        config=config,
    )


def run_pipeline_batch(
    image_paths=None,
    ocr_engine=None,
    lang=None,
    theme_threshold=None,
    include_containers=None,
    save_debug=None,
    debug_dir=None,
    config=None,
):
    config = config or _load_config()
    if image_paths is None:
        image_paths = _validating_image_paths(config["main"])
    elif isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]
    else:
        image_paths = list(image_paths)
    if not image_paths:
        raise ValueError("At least one image path is required")
    lib_path = config.get("s0_init", {}).get("ocr", {}).get("lib_dir")
    initialize_system(config, ocr_engine)

    results = []
    used_folder_names = set()
    for image_path in image_paths:
        image_stem = Path(image_path).stem
        folder_name = image_stem
        suffix = 2
        while folder_name in used_folder_names:
            folder_name = "{}_{}".format(image_stem, suffix)
            suffix += 1
        used_folder_names.add(folder_name)
        results.append(
            _run_single_image_pipeline(
                image_path=image_path,
                ocr_engine=ocr_engine,
                lang=lang,
                theme_threshold=theme_threshold,
                include_containers=include_containers,
                save_debug=save_debug,
                debug_dir=debug_dir,
                config=config,
                initialize_s0=False,
                image_output_folder=folder_name,
            )
        )
    return results


def _parse_args(config):
    settings = config["main"]
    ocr_settings = config["s2_ocr"]
    theme_settings = config["s1_theme"]
    output_settings = config["s7_output"]
    s0_ocr = config.get("s0_init").get("ocr", {})

    parser = argparse.ArgumentParser(
        description="Local offline UI element detector for Citrix screenshots (S0-S7)."
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="Screenshot paths (multiple images run sequentially)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output JSON path (default uses an image-specific folder under the configured output directory)",
    )
    parser.add_argument(
        "--engine",
        "-e",
        default=s0_ocr.get("engine"),
        choices=s0_ocr["engines"],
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
    args = parser.parse_args()
    if not args.images:
        args.images = _validating_image_paths(settings)
    if args.output and len(args.images) > 1:
        parser.error("--output can only be used with a single image")
    return args


if __name__ == "__main__":
    config = _load_config()
    args = _parse_args(config)
    pipeline_options = {
        "ocr_engine": args.engine,
        "lang": args.lang,
        "theme_threshold": args.theme_threshold,
        "include_containers": args.include_containers,
        "save_debug": args.save_debug,
        "config": config,
    }
    if len(args.images) == 1:
        results = [
            run_pipeline(
                image_path=args.images[0],
                output_json_path=args.output,
                **pipeline_options,
            )
        ]
    else:
        results = run_pipeline_batch(args.images, **pipeline_options)
"""
    for payload, out_file in results:
        print(
            "Done in {}s -> {}".format(payload["pipeline"]["elapsed_seconds"], out_file)
        )
        print("Elements detected: {}".format(payload["summary"]["element_count"]))
"""