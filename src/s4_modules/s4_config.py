"""Generic, dimensionless S4 defaults. Pixel floors are raster safeguards."""

DEFAULTS = {
    "min_dim_h": 0.48,
    "min_area_h2": 0.22,
    "max_small_h": 1.95,
    "row_max_h": 3.5,
    "edge_floor": 4,
    "edge_noise_multiplier": 3.0,
    "line_length_h": 0.45,
    "close_gap_h": 0.16,
    "side_band_h": 0.12,
    "side_coverage": 0.55,
    "min_rectangularity": 0.67,
    "dedup_edge_h": 0.16,
    "dedup_iou": 0.78,
    "max_candidates": 1800,
    "ocr_overlap": 0.62,
    "ocr_vertical_overlap": 0.62,
    "ocr_owner_margin": 0.10,
    "phrase_gap_h": 0.65,
    "row_offset_h": 0.42,
    "label_gap_h": 10.0,
    "label_above_gap_h": 1.5,
    "label_margin": 0.15,
    "toggle_gap_h": 1.4,
    "title_gap_h": 0.7,
    "tab_gap_h": 0.65,
    "chevron_zone_h": 1.5,
    "chevron_min_contrast": 12.0,
    "geometry_calibration": 1.0,
    "max_angle_deg": 5.0,
    "max_stroke_cv": 0.80,
    # L1 Table grid detection
    "table_min_cell_w_h": 2.0,
    "table_max_cell_h_h": 3.0,
    "table_line_thickness_h": 0.08,
    "table_intersection_tol_h": 0.25,
    "table_region_margin_h": 0.15,
    "table_min_rows": 2,
    "table_min_cols": 2,
    "table_suppress_max_h_h": 1.5,
}
PALETTE = {
    "text_input": (255, 140, 0),
    "dropdown": (255, 0, 255),
    "date_input": (0, 200, 255),
    "button": (0, 200, 0),
    "checkbox": (255, 255, 0),
    "radio": (0, 165, 255),
    "tab": (255, 0, 128),
    "group_box": (128, 128, 255),
    "panel": (140, 140, 140),
    "label": (0, 255, 128),
    "unknown_control": (200, 200, 200),
    "table": (0, 128, 255),
    "table_cell": (100, 200, 255),
}


def resolve_config(overrides=None):
    import math

    cfg = dict(DEFAULTS)
    ignored = []
    for key, value in (overrides or {}).items():
        if key not in cfg:
            ignored.append(key)
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Invalid S4 setting: " + key)
        cfg[key] = value
    for k in (
        "side_coverage",
        "min_rectangularity",
        "dedup_iou",
        "ocr_overlap",
        "ocr_vertical_overlap",
        "ocr_owner_margin",
        "label_margin",
    ):
        if cfg[k] > 1:
            raise ValueError(k + " must be <= 1")
    if int(cfg["max_candidates"]) != cfg["max_candidates"]:
        raise ValueError("max_candidates must be an integer")
    return cfg, sorted(ignored)
