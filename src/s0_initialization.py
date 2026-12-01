"""
S0 - System initialization and runtime configuration

Configures OpenCV, initializes OCR engine, and manages runtime resources
for the entire detection pipeline.
"""

import cv2
import numpy as np
import time
import json
import sys
import os
from pathlib import Path
import importlib.metadata


# Global runtime resources
_RUNTIME = None


def validate_runtime_config(config: dict) -> dict:
    """
    Validate runtime configuration dictionary and return validated config.

    Args:
        config: Full configuration dictionary from config.json

    Returns:
        Validated runtime configuration dict

    Raises:
        ValueError: If configuration is invalid
    """
    runtime_config = config.get("runtime", {})
    if not isinstance(runtime_config, dict):
        raise ValueError("'runtime' section must be a dictionary")

    # Validate OpenCV config
    opencv_config = runtime_config.get("opencv", {})
    if not isinstance(opencv_config, dict):
        raise ValueError("'runtime.opencv' must be a dictionary")

    num_threads = opencv_config.get("num_threads", 2)
    if not isinstance(num_threads, int) or num_threads < 0:
        raise ValueError("'runtime.opencv.num_threads' must be a non-negative integer")
    if isinstance(num_threads, bool):
        raise ValueError("'runtime.opencv.num_threads' must be an integer, not boolean")

    use_opencl = opencv_config.get("use_opencl", False)
    if not isinstance(use_opencl, bool):
        raise ValueError("'runtime.opencv.use_opencl' must be a boolean")

    use_optimized = opencv_config.get("use_optimized", True)
    if not isinstance(use_optimized, bool):
        raise ValueError("'runtime.opencv.use_optimized' must be a boolean")

    # Validate OCR config
    ocr_config = runtime_config.get("ocr", {})
    if not isinstance(ocr_config, dict):
        raise ValueError("'runtime.ocr' must be a dictionary")

    engine = ocr_config.get("engine", "rapidocr")
    if not isinstance(engine, str):
        raise ValueError("'runtime.ocr.engine' must be a string")
    engine = engine.lower()
    if engine not in ("tesseract", "rapidocr"):
        raise ValueError("'runtime.ocr.engine' must be 'tesseract' or 'rapidocr'")

    use_orientation_cls = ocr_config.get("use_orientation_cls", False)
    if not isinstance(use_orientation_cls, bool):
        raise ValueError("'runtime.ocr.use_orientation_cls' must be a boolean")

    rec_batch_num = ocr_config.get("rec_batch_num", 1)
    if not isinstance(rec_batch_num, int) or rec_batch_num < 1:
        raise ValueError("'runtime.ocr.rec_batch_num' must be a positive integer")
    if isinstance(rec_batch_num, bool):
        raise ValueError("'runtime.ocr.rec_batch_num' must be an integer, not boolean")

    intra_op_threads = ocr_config.get("intra_op_threads", 1)
    if not isinstance(intra_op_threads, int) or intra_op_threads < 1:
        raise ValueError("'runtime.ocr.intra_op_threads' must be a positive integer")
    if isinstance(intra_op_threads, bool):
        raise ValueError("'runtime.ocr.intra_op_threads' must be an integer, not boolean")

    inter_op_threads = ocr_config.get("inter_op_threads", 1)
    if not isinstance(inter_op_threads, int) or inter_op_threads < 1:
        raise ValueError("'runtime.ocr.inter_op_threads' must be a positive integer")
    if isinstance(inter_op_threads, bool):
        raise ValueError("'runtime.ocr.inter_op_threads' must be an integer, not boolean")

    warmup_enabled = ocr_config.get("warmup_enabled", False)
    if not isinstance(warmup_enabled, bool):
        raise ValueError("'runtime.ocr.warmup_enabled' must be a boolean")

    # Validate model paths
    model_paths = ocr_config.get("model_paths", {})
    if not isinstance(model_paths, dict):
        raise ValueError("'runtime.ocr.model_paths' must be a dictionary")

    return {
        "opencv": {
            "num_threads": num_threads,
            "use_opencl": use_opencl,
            "use_optimized": use_optimized,
        },
        "ocr": {
            "engine": engine,
            "use_orientation_cls": use_orientation_cls,
            "rec_batch_num": rec_batch_num,
            "intra_op_threads": intra_op_threads,
            "inter_op_threads": inter_op_threads,
            "warmup_enabled": warmup_enabled,
            "model_paths": model_paths,
        },
    }


def _validate_model_files(model_paths: dict, engine_name: str, config_dir: Path):
    """Validate that required model files exist locally."""
    if engine_name == "rapidocr":
        det_path = model_paths.get("det")
        rec_path = model_paths.get("rec")
        if not det_path:
            raise FileNotFoundError("RapidOCR detection model path not specified")
        if not rec_path:
            raise FileNotFoundError("RapidOCR recognition model path not specified")

        # Resolve paths relative to config directory
        det_path = (config_dir / det_path).resolve() if not Path(det_path).is_absolute() else Path(det_path)
        rec_path = (config_dir / rec_path).resolve() if not Path(rec_path).is_absolute() else Path(rec_path)

        if not det_path.is_file():
            raise FileNotFoundError(f"RapidOCR detection model not found: {det_path}")
        if not rec_path.is_file():
            raise FileNotFoundError(f"RapidOCR recognition model not found: {rec_path}")

        cls_path = model_paths.get("cls")
        if cls_path:
            cls_path = (config_dir / cls_path).resolve() if not Path(cls_path).is_absolute() else Path(cls_path)
            if not cls_path.is_file():
                raise FileNotFoundError(f"RapidOCR classification model not found: {cls_path}")

        dict_path = model_paths.get("rec_dict")
        if dict_path:
            dict_path = (config_dir / dict_path).resolve() if not Path(dict_path).is_absolute() else Path(dict_path)
            if not dict_path.is_file():
                raise FileNotFoundError(f"RapidOCR recognition dictionary not found: {dict_path}")

        # Return resolved paths
        return {
            "det": str(det_path),
            "rec": str(rec_path),
            "cls": str(cls_path) if cls_path else None,
            "rec_dict": str(dict_path) if dict_path else None,
        }

    return {}


def _validate_tesseract_resources(config_dir: Path, model_paths: dict, engine_name: str) -> None:
    """Validate Tesseract executable and language resources."""
    import shutil

    if not shutil.which("tesseract"):
        raise FileNotFoundError("Tesseract executable not found in PATH. Please install tesseract and ensure it's in your system PATH.")

    lang_resources = model_paths.get("lang_resources", [])
    if lang_resources:
        lang_dir = config_dir / "tesseract_languages"
        for lang in lang_resources:
            lang_file = lang_dir / f"{lang}.traineddata"
            if not lang_file.is_file():
                raise FileNotFoundError(f"Tesseract language file not found: {lang_file}")


def initialize_system(config: dict, engine_name: str = None, config_dir: Path = None) -> dict:
    """
    Initialize system runtime resources once per process.

    Args:
        config: Configuration dictionary loaded from config.json
        engine_name: Optional engine name to override config ("tesseract" or "rapidocr")
        config_dir: Optional directory used to resolve relative model paths.
            Defaults to the directory containing this module.

    Returns:
        Dictionary with initialized resources and initialization report
    """
    global _RUNTIME

    # Normalize and validate the engine override BEFORE any reuse short-circuit so that
    # an invalid override is always reported clearly, independent of prior state.
    if engine_name is not None:
        if not isinstance(engine_name, str):
            raise ValueError("engine_name override must be a string")
        engine_name = engine_name.lower().strip()
        if engine_name not in ("tesseract", "rapidocr"):
            raise ValueError(f"Unsupported OCR engine: {engine_name}. Expected 'tesseract' or 'rapidocr'.")

    # Validate configuration before checking for an existing runtime.
    validated = validate_runtime_config(config)
    opencv_config = validated["opencv"]
    ocr_config = validated["ocr"]

    effective_engine = engine_name if engine_name is not None else ocr_config["engine"]

    if _RUNTIME is not None:
        # Verify the existing runtime matches the requested configuration
        existing = _RUNTIME
        if existing["engine_name"] != effective_engine:
            raise ValueError(
                f"Conflicting initialization: existing engine is '{existing['engine_name']}', "
                f"requested '{effective_engine}'"
            )
        return _RUNTIME

    init_start = time.perf_counter()

    # Resolve config directory for relative model paths
    if config_dir is None:
        config_path = Path(__file__).resolve().parent.parent / "config.json"
        config_dir = config_path.parent

    # --- Configure OCR Engine FIRST (RapidOCR may initialize ONNX Runtime which affects OpenCV) ---
    engine_name = effective_engine

    # Validate model files before initializing engine (offline mode)
    resolved_model_paths = _validate_model_files(ocr_config["model_paths"], engine_name, config_dir)

    if engine_name == "tesseract":
        _validate_tesseract_resources(config_dir, ocr_config["model_paths"], engine_name)

    # Prevent automatic network downloads
    os.environ.setdefault("RAPIDOCR_OFFLINE", "1")

    # Initialize OCR engine
    ocr_engine = None
    if engine_name == "rapidocr":
        # Set ONNX Runtime environment variables for thread control BEFORE importing RapidOCR
        os.environ.setdefault("OMP_NUM_THREADS", str(ocr_config["intra_op_threads"]))
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("ORT_THREAD_POOL_SIZE", str(ocr_config["intra_op_threads"]))

        from rapidocr import RapidOCR
        # Configure via params - RapidOCR doesn't expose sess_options directly
        # Use correct parameter names matching RapidOCR config structure
        ocr_engine = RapidOCR(params={
            "Global.use_cls": ocr_config["use_orientation_cls"],
            "Rec.rec_batch_num": ocr_config["rec_batch_num"],
            "EngineConfig.onnxruntime.intra_op_num_threads": ocr_config["intra_op_threads"],
            "EngineConfig.onnxruntime.inter_op_num_threads": ocr_config["inter_op_threads"],
        })
    elif engine_name == "tesseract":
        # Tesseract is initialized lazily via pytesseract
        ocr_engine = "tesseract"
    else:
        raise ValueError(f"Unsupported OCR engine: {engine_name}")

    # --- Optional warm-up ---
    warmup_success = False
    warmup_duration = 0.0
    if ocr_config["warmup_enabled"] and engine_name == "rapidocr":
        # Create synthetic text image for warm-up (exercises detection + recognition)
        dummy_img = np.full((128, 256, 3), 255, dtype=np.uint8)  # white background
        # Draw synthetic text
        cv2.putText(dummy_img, "Warmup", (32, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.putText(dummy_img, "Test 123", (32, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        warmup_start = time.perf_counter()
        try:
            result = ocr_engine(dummy_img)
            warmup_duration = time.perf_counter() - warmup_start
            # Verify recognition actually occurred
            txts = getattr(result, "txts", None)
            warmup_success = txts is not None and len(txts) > 0
        except Exception as e:
            warmup_duration = time.perf_counter() - warmup_start
            warmup_success = False

    # --- NOW configure OpenCV (after RapidOCR init which may affect OpenCV settings) ---
    cv2.setNumThreads(opencv_config["num_threads"])
    cv2.ocl.setUseOpenCL(opencv_config["use_opencl"])
    cv2.setUseOptimized(opencv_config["use_optimized"])

    init_time = time.perf_counter() - init_start

    # --- Build initialization report ---
    # Verify ONNX Runtime execution providers for CPU-only
    providers = []
    if engine_name == "rapidocr":
        try:
            # Check actual inference session providers (not just available)
            if ocr_engine is not None and hasattr(ocr_engine, 'text_det') and ocr_engine.text_det is not None:
                det_session = getattr(ocr_engine.text_det, 'session', None)
                if det_session is not None:
                    inner_session = getattr(det_session, 'session', None)
                    if inner_session is not None:
                        providers = inner_session.get_providers()
        except Exception:
            pass

    init_report = {
        "initialized": True,
        "init_time_seconds": round(init_time, 4),
        "opencv": {
            "version": cv2.__version__,
            "num_threads": cv2.getNumThreads(),
            "use_opencl": cv2.ocl.useOpenCL(),
            "use_optimized": cv2.useOptimized(),
        },
        "ocr": {
            "engine": engine_name,
            "use_orientation_cls": ocr_config["use_orientation_cls"],
            "rec_batch_num": ocr_config["rec_batch_num"],
            "intra_op_threads": ocr_config["intra_op_threads"],
            "inter_op_threads": ocr_config["inter_op_threads"],
            "warmup_enabled": ocr_config["warmup_enabled"],
            "warmup_success": warmup_success if ocr_config["warmup_enabled"] else None,
            "warmup_duration_seconds": round(warmup_duration, 4) if ocr_config["warmup_enabled"] else None,
            "onnx_providers": providers if providers else None,
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
        },
        "library_versions": {},
    }

    # Add library versions
    try:
        import rapidocr
        init_report["library_versions"]["rapidocr"] = getattr(rapidocr, "__version__", "unknown")
    except ImportError:
        pass

    try:
        import pytesseract
        init_report["library_versions"]["pytesseract"] = getattr(pytesseract, "__version__", "unknown")
    except ImportError:
        pass

    # Try to get Tesseract version
    if engine_name == "tesseract":
        try:
            init_report["library_versions"]["tesseract"] = str(pytesseract.get_tesseract_version())
        except Exception:
            pass

    # Try to get ONNX Runtime version
    try:
        import onnxruntime
        init_report["library_versions"]["onnxruntime"] = getattr(onnxruntime, "__version__", "unknown")
    except ImportError:
        pass

    # Store runtime configuration snapshot (without live objects)
    runtime_config_snapshot = {
        "opencv": opencv_config,
        "ocr": {k: v for k, v in ocr_config.items() if k != "model_paths"},
        "model_paths_resolved": resolved_model_paths,
    }

    _RUNTIME = {
        "config": config,
        "init_report": init_report,
        "ocr_engine": ocr_engine,
        "engine_name": engine_name,
        "runtime_config": runtime_config_snapshot,
    }

    return _RUNTIME


def get_runtime() -> dict:
    """Get current runtime resources. Raises if not initialized."""
    if _RUNTIME is None:
        raise RuntimeError("System not initialized. Call initialize_system() first.")
    return _RUNTIME


def get_ocr_engine():
    """Get initialized OCR engine instance."""
    return get_runtime()["ocr_engine"]


def get_engine_name() -> str:
    """Get active OCR engine name."""
    return get_runtime()["engine_name"]


def get_runtime_config() -> dict:
    """Get the snapshot of runtime configuration used at initialization."""
    return get_runtime()["runtime_config"]


#--standalone debug execution----------------------------------------------

if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Load config
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    runtime = initialize_system(config)

    # Print initialization report (serializable)
    print(json.dumps(runtime["init_report"], indent=2, ensure_ascii=False))