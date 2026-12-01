"""Shared, in-memory S0–S5 runner for the current project API.

No capture, GUI, or debug-file I/O here. Construct and use on one worker thread.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
import json
import cv2
import numpy as np
from PIL import Image


def load_config(path, engine=None):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    runtime = cfg.setdefault("runtime", {}).setdefault("ocr", {})
    ocr = cfg.setdefault("s2_ocr", {})
    if engine is None and runtime.get("engine") and ocr.get("engine") and runtime["engine"] != ocr["engine"]:
        raise ValueError("Conflicting runtime.ocr.engine and s2_ocr.engine")
    chosen = engine or runtime.get("engine") or ocr.get("engine") or "rapidocr"
    runtime["engine"] = ocr["engine"] = chosen
    for name, value in runtime.get("model_paths", {}).items():
        if value:
            runtime["model_paths"][name] = str((path.parent / value).resolve())
    return cfg


@dataclass
class FrameResult:
    frame_id: int
    captured_at: float
    width: int
    height: int
    capture_ms: float
    stages: dict
    timings_ms: dict
    processing_ms: float
    init_ms: float
    engine: str
    error: str | None = None


class PipelineRunner:
    def __init__(self, config):
        from src.s0_initialization import initialize_system
        from src.s1_detect_theme import detect_theme_from_image
        from src.s2_ocr_text_height import run_ocr_stage
        from src.s3_pre_process import build_border_map_from_array
        from src.s4_geometry_and_classify import run_geometry_and_classify
        from src.s5_ui_state import infer_ui_states
        self.config = deepcopy(config)
        self.theme = detect_theme_from_image
        self.ocr = run_ocr_stage
        self.preprocess = build_border_map_from_array
        self.classify = run_geometry_and_classify
        self.states = infer_ui_states
        started = perf_counter()
        self.runtime = initialize_system(self.config)
        self.init_ms = (perf_counter() - started) * 1000
        self.engine = self.runtime["engine_name"]
        self.frame_id = 0

    def run(self, bgr, captured_at, capture_ms=0.0):
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
            raise ValueError("Expected nonempty uint8 BGR screenshot")
        h, w = bgr.shape[:2]
        self.frame_id += 1
        stages, timings = {}, {}
        started = perf_counter()
        stage = 1
        error = None

        def timed(number, fn, *args, **kwargs):
            nonlocal stage
            stage = number
            t = perf_counter()
            try:
                result = fn(*args, **kwargs)
                stages[number] = result
                return result
            finally:
                timings[number] = (perf_counter() - t) * 1000

        try:
            cfg = self.config
            s1 = cfg.get("s1_theme", {})
            # Include PIL conversion in S1 timing.
            theme = timed(1, lambda: self.theme(
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                threshold=s1.get("threshold", 115),
                max_sample_width=s1.get("max_sample_width", s1.get("downscaling_width", 320)),
                ambiguity_margin=s1.get("ambiguity_margin", 15)))
            theme_name = theme["detected_theme"]
            s2 = cfg.get("s2_ocr", {})
            ocr = timed(2, self.ocr, bgr, engine=self.engine,
                        lang=s2.get("lang"), min_confidence=s2.get("min_confidence", 0.4),
                        fallback_text_height=s2.get("fallback_text_height", 14.0),
                        theme_hint=theme_name,
                        preprocess_invert=s2.get("preprocess_invert", False),
                        ocr_engine_instance=self.runtime["ocr_engine"], save_debug_image=False)
            if (ocr["image_width"], ocr["image_height"]) != (w, h):
                raise ValueError("S2 coordinates do not match captured frame")
            s3 = cfg.get("s3_preprocess", {})
            pre = timed(3, self.preprocess, bgr,
                        scale=s3.get("scale", 1.0), theme_hint=theme_name,
                        canny_low=s3.get("canny_low", 50), canny_high=s3.get("canny_high", 140),
                        blackhat_thresh=s3.get("blackhat_thresh", 48),
                        generate_text_mask=s3.get("generate_text_mask", True), save_debug_images=False)
            if pre["border_img"].shape != (h, w):
                raise ValueError("S3 edge map dimensions do not match frame")
            # Current S4 mutates input OCR confidence. Isolate S2 display evidence.
            classified = timed(4, lambda: self.classify(
                bgr, pre["border_img"], initial_labels=deepcopy(ocr["initial_labels"]),
                raw_ocr_items=deepcopy(ocr["raw_items"]), phrase_items=deepcopy(ocr["phrase_items"]),
                detected_theme=theme_name, text_height=ocr["text_height"],
                geometry_config=cfg.get("s4_geometry", {})))
            if (classified["width"], classified["height"]) != (w, h):
                raise ValueError("S4 dimensions do not match captured frame")
            # Compatibility bridge for the current S5's ui_state config reader.
            state_cfg = dict(cfg.get("s5_state", {}))
            state_cfg.update(cfg.get("ui_state", {}))
            state_cfg.setdefault("ink_threshold", state_cfg.get("toggle_ink_threshold", 0.14))
            state_cfg.pop("toggle_ink_threshold", None)
            states = timed(5, self.states, bgr, classified["elements"],
                           detected_theme=theme_name, config={"ui_state": state_cfg})
            if (states["width"], states["height"]) != (w, h):
                raise ValueError("S5 dimensions do not match captured frame")
        except Exception as exc:
            # Do not publish a failed stage as successful; preserve earlier stages.
            stages.pop(stage, None)
            # Avoid logging exception messages containing recognized sensitive text.
            error = f"S{stage}: {type(exc).__name__} (see stage validation in local debug session)"
        return FrameResult(self.frame_id, captured_at, w, h, capture_ms, stages, timings,
                           (perf_counter() - started) * 1000, self.init_ms, self.engine, error)
