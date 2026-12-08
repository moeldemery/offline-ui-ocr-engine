"""
S0 - System initialization and runtime configuration (FROZEN)

Single entry point: run_s0(config) -> dict

BLOCK CONTRACT:
    - Emits NO files. All diagnostics live in the returned dict.
    - Heavy work (engine construction, warmup) happens exactly once per process
      per engine.
    - Model files, Tesseract executable, and language resources are validated
      before any engine is constructed. Primary engine must succeed; secondary
      engine failures are recorded in engine_availability and do NOT raise.
    - Config namespace: 's0' preferred, 'runtime' fallback, per-key merge.
    - Config flags:
        s0.emit_init_report   (bool, default True)  - include library versions,
                                                      ONNX providers, env info.
        s0.allow_online       (bool, default False) - if False, forces
                                                      RAPIDOCR_OFFLINE=1.
        s0.ocr.init_secondary (bool, default True)  - also initialize the
                                                      non-primary engine.

RETURN CONTRACT (run_s0):
    {
        # --- Primary engine (canonical) ---
        "primary_engine_name": "rapidocr" | "tesseract",
        "primary_engine":      <engine instance> | "tesseract",

        # --- Secondary engine (optional, may be None) ---
        "secondary_engine_name": "tesseract" | "rapidocr" | None,
        "secondary_engine":      <engine instance> | "tesseract" | None,

        # --- All engines keyed by name (values may be None) ---
        "engines": {
            "rapidocr":  <instance> | None,
            "tesseract": "tesseract" | None,
        },

        # --- Per-engine diagnostics for validation / substitution ---
        "engine_availability": {
            "rapidocr":  {"available": bool, "initialized": bool, "error": str|None},
            "tesseract": {"available": bool, "initialized": bool, "error": str|None},
        },

        # --- Diagnostics (produced only when emit_init_report=True) ---
        "init_report": {...},

        # --- Config snapshot (no live objects, no model paths) ---
        "runtime_config": {...},

        # --- Original config (for reference) ---
        "config": <original dict>,

        # --- Backward-compat aliases (same values as primary_*) ---
        "engine_name":  "rapidocr" | "tesseract",     # == primary_engine_name
        "ocr_engine":   <engine instance>,            # == primary_engine
    }
"""

import copy
import cv2
import numpy as np
import time
import json
import sys
import os
import threading
from pathlib import Path
from importlib.metadata import version


# Module-level singleton and signature. Tests reset both to None.
_RUNTIME = None
_RUNTIME_SIGNATURE = None
_INIT_LOCK = threading.Lock()

# Single source of truth for supported engines (config cannot override this).
_SUPPORTED_ENGINES = ("rapidocr", "tesseract")

# ---------------------------------------------------------------------------
# Config resolution (namespace migration s0 <-> runtime)
# ---------------------------------------------------------------------------

def _resolve_s0_config(config: dict) -> dict:
    """
    Resolve the S0 config from 's0' and/or 'runtime' namespaces.

    - 's0' is the preferred namespace.
    - 'runtime' is kept for backward compatibility.
    - If both exist, values from 's0' override 'runtime' per-key at the
      top level and one level deep (so s0.opencv.num_threads overrides
      runtime.opencv.num_threads without discarding runtime.opencv's
      other keys).
    """
    if "s0_init" in config and not isinstance(config["s0_init"], dict):
        raise ValueError("'s0' section must be a dictionary")
    if "runtime" in config and not isinstance(config["runtime"], dict):
        raise ValueError("'runtime' section must be a dictionary")

    runtime_section = config.get("runtime", {})
    s0_section = config.get("s0_init", {})

    merged = dict(runtime_section)
    for key, value in s0_section.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_runtime_config(config: dict) -> dict:
    """
    Validate S0 config and return a normalized dict.

    Returns:
        Normalized dict with keys: opencv, ocr, emit_init_report, allow_online.

    Raises:
        ValueError: If any field is invalid.
    """
    s0_config = _resolve_s0_config(config)

    # Validate control flags first, before any resource initialization.
    emit_init_report = s0_config.get("emit_init_report", True)
    if not isinstance(emit_init_report, bool):
        raise ValueError("'emit_init_report' must be a boolean (in 's0' or 'runtime')")

    allow_online = s0_config.get("allow_online", False)
    if not isinstance(allow_online, bool):
        raise ValueError(
            "'allow_online' must be a boolean (in 's0' or 'runtime')"
        )

    # --- OpenCV ---
    opencv_config = s0_config.get("opencv", {})
    if not isinstance(opencv_config, dict):
        raise ValueError("'opencv' section must be a dictionary")

    num_threads = opencv_config.get("num_threads", 2)
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 0:
        raise ValueError("'opencv.num_threads' must be a non-negative integer")

    use_opencl = opencv_config.get("use_opencl", False)
    if not isinstance(use_opencl, bool):
        raise ValueError("'opencv.use_opencl' must be a boolean")

    use_optimized = opencv_config.get("use_optimized", True)
    if not isinstance(use_optimized, bool):
        raise ValueError("'opencv.use_optimized' must be a boolean")

    # --- OCR ---
    ocr_config = s0_config.get("ocr", {})
    if not isinstance(ocr_config, dict):
        raise ValueError("'ocr' section must be a dictionary")

    engine = ocr_config.get("engine", "rapidocr")
    if not isinstance(engine, str):
        raise ValueError("'ocr.engine' must be a string")
    engine = engine.lower().strip()
    if engine not in  _SUPPORTED_ENGINES:
        raise ValueError(
            f"'ocr.engine' must be one of {_SUPPORTED_ENGINES}, got '{engine}'"
        )

    init_secondary = ocr_config.get("init_secondary", True)
    if not isinstance(init_secondary, bool):
        raise ValueError("'ocr.init_secondary' must be a boolean")
    

    use_orientation_cls = ocr_config.get("use_orientation_cls", False)
    if not isinstance(use_orientation_cls, bool):
        raise ValueError("'ocr.use_orientation_cls' must be a boolean")

    rec_batch_num = ocr_config.get("rec_batch_num", 1)
    if isinstance(rec_batch_num, bool) or not isinstance(rec_batch_num, int) or rec_batch_num < 1:
        raise ValueError("'ocr.rec_batch_num' must be a positive integer")

    intra_op_threads = ocr_config.get("intra_op_threads", 1)
    if isinstance(intra_op_threads, bool) or not isinstance(intra_op_threads, int) or intra_op_threads < 1:
        raise ValueError("'ocr.intra_op_threads' must be a positive integer")

    inter_op_threads = ocr_config.get("inter_op_threads", 1)
    if isinstance(inter_op_threads, bool) or not isinstance(inter_op_threads, int) or inter_op_threads < 1:
        raise ValueError("'ocr.inter_op_threads' must be a positive integer")

    warmup_enabled = ocr_config.get("warmup_enabled", False)
    if not isinstance(warmup_enabled, bool):
        raise ValueError("'ocr.warmup_enabled' must be a boolean")

    model_paths = ocr_config.get("model_paths", {})
    if not isinstance(model_paths, dict):
        raise ValueError("'ocr.model_paths' must be a dictionary")

    # Validate lang_resources is a list (if present) — a bare string would
    # silently iterate char-by-char in _validate_tesseract_resources.
    lang_resources = ocr_config.get("lang_resources", ["deu"])
    if not isinstance(lang_resources, list):
        raise ValueError("'ocr.model_paths.lang_resources' must be a list of language codes")
    
    return {
        "opencv": {
            "num_threads": num_threads,
            "use_opencl": use_opencl,
            "use_optimized": use_optimized,
        },
        "ocr": {
            "engine": engine,
            "init_secondary": init_secondary,
            "use_orientation_cls": use_orientation_cls,
            "rec_batch_num": rec_batch_num,
            "intra_op_threads": intra_op_threads,
            "inter_op_threads": inter_op_threads,
            "warmup_enabled": warmup_enabled,
            "model_paths": model_paths,
        },
        "emit_init_report": emit_init_report,
        "allow_online": allow_online,
    }

# ---------------------------------------------------------------------------
# Model file validation (returns resolved absolute Paths, NOT strings)
# ---------------------------------------------------------------------------

def _resolve_model_path(raw_value, lib_dir: Path):
    """Resolve a config model path (str or Path) to an absolute Path."""
    p = Path(str(raw_value))
    if not p.is_absolute():
        p = (lib_dir / p).resolve()
    return p

def _validate_model_files(model_paths: dict, engine_name: str, lib_dir: Path) -> dict:
    """
    Validate model files exist. Returns dict of {name: resolved_abs_path_str}.
    Raises FileNotFoundError if a required file is missing.
    """
    if engine_name != "rapidocr":
        return {}
    
    det_raw = model_paths.get("det")
    rec_raw = model_paths.get("rec")
    if not det_raw:
        raise FileNotFoundError("RapidOCR detection model path not specified")
    if not rec_raw:
        raise FileNotFoundError("RapidOCR recognition model path not specified")
    det_path = _resolve_model_path(det_raw, lib_dir)
    rec_path = _resolve_model_path(rec_raw, lib_dir)

    if not det_path.is_file():
        raise FileNotFoundError(f"RapidOCR detection model not found: {det_path}")
    if not rec_path.is_file():
        raise FileNotFoundError(f"RapidOCR recognition model not found: {rec_path}")

    cls_path = None
    cls_raw = model_paths.get("cls")
    if cls_raw:
        cls_path = _resolve_model_path(cls_raw, lib_dir)
        if not cls_path.is_file():
            raise FileNotFoundError(f"RapidOCR classification model not found: {cls_path}")

    dict_path = None
    dict_raw = model_paths.get("rec_dict")
    if dict_raw:
        dict_path = _resolve_model_path(dict_raw, lib_dir)
        if not dict_path.is_file():
            raise FileNotFoundError(f"RapidOCR recognition dictionary not found: {dict_path}")

    return {
        "det": str(det_path),
        "rec": str(rec_path),
        "cls": str(cls_path) if cls_path else None,
        "rec_dict": str(dict_path) if dict_path else None,
    }


def _validate_tesseract_resources(lib_dir: Path, model_paths: dict) -> None:
    """Validate Tesseract executable and language resources."""
    import shutil

    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        raise FileNotFoundError(
            "Tesseract executable not found in PATH. "
            "Please install tesseract and ensure it's in your system PATH."
        )

    lang_resources = model_paths.get("lang_resources", [])
    # Note: list type already validated in validate_runtime_config, but defensive here.
    if lang_resources:
        lang_dir = lib_dir / "tesseract_languages"
        if not lang_dir.is_dir():
            raise FileNotFoundError(
                f"Tesseract language directory not found: {lang_dir}"
            )
        for lang in lang_resources:
            if not isinstance(lang, str):
                raise ValueError(f"Language code must be a string, got {type(lang).__name__}")
            lang_file = lang_dir / f"{lang}.traineddata"
            if not lang_file.is_file():
                raise FileNotFoundError(f"Tesseract language file not found: {lang_file}")
        os.environ["TESSDATA_PREFIX"] = str(lang_dir)
        # Configure pytesseract to use the validated executable
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tesseract_bin
    except ImportError as exc:
        raise FileNotFoundError(
            "pytesseract not installed. Install with: pip install pytesseract"
        ) from exc

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

# Per-engine initialization (never raises — returns error in tuple)
# ---------------------------------------------------------------------------

def _init_engine(engine_name: str, ocr_config: dict, lib_dir: Path):
    """
    Initialize a single engine. Returns (engine_instance, resolved_paths, error_or_None).

    Never raises on engine construction / resource validation failure.
    Callers decide whether a failure is fatal (primary) or soft (secondary).
    """
    if engine_name == "rapidocr":
        try:
            # use_orientation_cls requires an explicit cls model
            if ocr_config.get("use_orientation_cls", False) and not ocr_config.get("model_paths", {}).get("cls"):
                raise ValueError(
                    "use_orientation_cls=True requires 'model_paths.cls' to be specified"
                )
            resolved_paths = _validate_model_files(
               model_paths= ocr_config.get("model_paths", {}), engine_name=engine_name,lib_dir = lib_dir
            )
            # ONNX Runtime thread settings must be present before import.
            os.environ.setdefault("OMP_NUM_THREADS", str(ocr_config.get("intra_op_threads", 1)))
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            os.environ.setdefault("ORT_THREAD_POOL_SIZE", str(ocr_config.get("intra_op_threads", 1)))

            from rapidocr import RapidOCR
            params = {
                "Global.use_cls": ocr_config["use_orientation_cls"],
                "Rec.rec_batch_num": ocr_config["rec_batch_num"],
                "EngineConfig.onnxruntime.intra_op_num_threads":
                    ocr_config["intra_op_threads"],
                "EngineConfig.onnxruntime.inter_op_num_threads":
                    ocr_config["inter_op_threads"],
                "Det.model_path": resolved_paths["det"],
                "Rec.model_path": resolved_paths["rec"],
            }

            if resolved_paths["cls"] is not None:
                params["Cls.model_path"] = resolved_paths["cls"]

            if resolved_paths["rec_dict"] is not None:
                params["Rec.rec_keys_path"] = resolved_paths["rec_dict"]

            engine = RapidOCR(params=params)

            return engine, resolved_paths, None
        except Exception as exc:
            return None, {}, exc


    if engine_name == "tesseract":
        try:
            _validate_tesseract_resources(lib_dir=lib_dir, model_paths=ocr_config.get("model_paths", {}))
            return "tesseract", {}, None
        except Exception as exc:
            return None, {}, exc

    return None, {}, f"Unknown engine: {engine_name}"


#--------------------------------------
#warmup function for rapidocr engine
#--------------------------------------
def _warmup_rapidocr(engine):
    """Warm up a RapidOCR engine. Returns (success, duration_seconds, error_or_None)."""
    try:
        dummy_img = np.full((128, 256, 3), 255, dtype=np.uint8)
        cv2.putText(dummy_img, "Warmup", (32, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.putText(dummy_img, "Test 123", (32, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        start = time.perf_counter()
        result = engine(dummy_img)
        duration = time.perf_counter() - start
        txts = getattr(result, "txts", None)
        success = txts is not None and len(txts) > 0
        return success, duration, None
    except Exception as exc:
        return False, 0.0, exc


# ---------------------------------------------------------------------------
# Primary entry point (thread-safe)
# ---------------------------------------------------------------------------

def initialize_system(config: dict, engine_name: str = None) -> dict:
    """
    Single public entry point for S0.

    Initializes the primary OCR engine (must succeed) and optionally the
    secondary engine (failure is soft, recorded in engine_availability).

    Args:
        config: Full pipeline config dict.
        engine_name: Optional primary engine override.

    Returns:
        Runtime dict — see module docstring for the full contract.

    Raises:
        ValueError: Config invalid, engine override invalid, or conflicts with
                    an already-initialized runtime.
        RuntimeError: Primary engine failed to initialize.
    """
    
    with _INIT_LOCK:
        return _run_s0_locked(config, engine_name)



def _run_s0_locked(config: dict, engine_name: str) -> dict:
    global _RUNTIME, _RUNTIME_SIGNATURE

    # --- Validate override FIRST (before singleton check) ---
    if engine_name is not None:
        if not isinstance(engine_name, str):
            raise ValueError("engine_name override must be a string")
        engine_name = engine_name.lower().strip()
        if engine_name not in config.get("ocr", {}).get("engines", ["rapidocr", "tesseract"]):
            raise ValueError(
                f"Unsupported OCR engine: {engine_name}. Expected one of {_SUPPORTED_ENGINES}."
            )

    # --- Validate config ---
    validated = validate_runtime_config(config)
    opencv_config = validated["opencv"]
    ocr_config = validated["ocr"]
    emit_init_report = validated["emit_init_report"]
    allow_online = validated["allow_online"]

    primary_name = engine_name if engine_name is not None else ocr_config["engine"]
    secondary_name = "tesseract" if primary_name == "rapidocr" else "rapidocr"
    init_secondary = ocr_config.get("init_secondary", True)

    lib_dir = config.get("s0_init").get("ocr").get("lib_dir","libs")

    # --- Build initialization signature for conflict detection (FIX #4) ---
    # The signature captures everything that affects the runtime singleton.
    # Equivalent configs using 's0' or 'runtime' namespaces produce the same
    # signature because validation normalizes them first.
    signature = (
        json.dumps(validated, sort_keys=True, default=str),
        str(lib_dir),
        primary_name,
    )

    # --- Singleton reuse with signature verification ---
    if _RUNTIME is not None:
        if signature != _RUNTIME_SIGNATURE:
            raise ValueError(
                "Conflicting initialization: S0 settings or config_dir changed "
                "since the first run_s0() call in this process. "
                "Restart the process (or reset _RUNTIME in tests) to change S0 config."
            )
        return _RUNTIME
    init_start = time.perf_counter()


    # --- Enforce offline guarantee BEFORE any engine import ---
    if not allow_online:
        os.environ["RAPIDOCR_OFFLINE"] = "1"

    # --- Initialize primary (fatal on failure) ---
    primary_engine, primary_paths, primary_error = _init_engine(primary_name, ocr_config, lib_dir)
    if primary_engine is None:
        raise RuntimeError(
            f"S0: failed to initialize PRIMARY engine '{primary_name}': "
            f"{type(primary_error).__name__}: {primary_error}"
        ) from primary_error

    # --- Initialize secondary (soft: failure recorded, not raised) ---
    secondary_engine = None
    secondary_error = None
    secondary_paths = {}
    if init_secondary:
        secondary_engine, secondary_paths, secondary_error = _init_engine(
            secondary_name, ocr_config, lib_dir
        )

    # --- Warmup the rapidocr engine (regardless of primary/secondary role) FIX #8 ---
    rapid_engine = primary_engine if primary_name == "rapidocr" else secondary_engine
    warmup_success = None
    warmup_duration = None
    warmup_error = None
    if ocr_config["warmup_enabled"] and rapid_engine is not None:
        warmup_success, warmup_duration, warmup_error = _warmup_rapidocr(rapid_engine)

    # --- Configure OpenCV AFTER engine init ---
    cv2.setNumThreads(opencv_config["num_threads"])
    cv2.ocl.setUseOpenCL(opencv_config["use_opencl"])
    cv2.setUseOptimized(opencv_config["use_optimized"])

    init_time = time.perf_counter() - init_start

    # --- Build init_report ---
    if emit_init_report:
        providers = []
        rapid_for_providers = primary_engine if primary_name == "rapidocr" else secondary_engine
        if rapid_for_providers is not None:
            try:
                if hasattr(rapid_for_providers, "text_det") and rapid_for_providers.text_det is not None:
                    det_session = getattr(rapid_for_providers.text_det, "session", None)
                    if det_session is not None:
                        inner_session = getattr(det_session, "session", None)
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
            "primary": {
                "engine": primary_name,
                "use_orientation_cls": ocr_config["use_orientation_cls"],
                "rec_batch_num": ocr_config["rec_batch_num"],
                "intra_op_threads": ocr_config["intra_op_threads"],
                "inter_op_threads": ocr_config["inter_op_threads"],
                "warmup_enabled": ocr_config["warmup_enabled"],
                "warmup_success": warmup_success ,
                "warmup_duration_seconds": round(warmup_duration, 4) if warmup_duration is not None else None,
                "warmup_error": f"{type(warmup_error).__name__}: {warmup_error}" if warmup_error else None,
                "onnx_providers": providers if providers else None,
            },
            "secondary": {
                "engine": secondary_name if init_secondary else None,
                "initialized": secondary_engine is not None,
                "error": f"{type(secondary_error).__name__}: {secondary_error}" if secondary_error else None,
            },
            "environment": {
                "python_version": sys.version.split()[0],
                "numpy_version": np.__version__,
            },
            "library_versions": {},
        }

        #library versions via importlib.metadata, with __version__ fallback
        for package in ("rapidocr", "pytesseract", "onnxruntime"):
            try:
                init_report["library_versions"][package] = version(package)
            except Exception:
                try:
                    mod = __import__(package)
                    init_report["library_versions"][package] = getattr(mod, "__version__", "unknown")
                except Exception:
                    pass
        # Tesseract version — only if tesseract was initialized
        if primary_engine == "tesseract" or secondary_engine == "tesseract":
            try:
                import pytesseract
                init_report["library_versions"]["tesseract"] = str(pytesseract.get_tesseract_version())
            except Exception:
                pass
    else:
        init_report = {
            "initialized": True,
            "init_time_seconds": round(init_time, 4),
        }

    # backward-compat alias — main.py reads init_report["ocr"]
    init_report["ocr"] = init_report.get("primary", {})

    # --- Build runtime dict ---
    engines = {primary_name: primary_engine, secondary_name: secondary_engine}


    availability = {
        primary_name: {"available": True, "initialized": True, "error": None},
        secondary_name: {
            "available": secondary_engine is not None,
            "initialized": secondary_engine is not None,
            "error": f"{type(secondary_error).__name__}: {secondary_error}" if secondary_error else None,
        },
    }

    runtime_config_snapshot = {
        "opencv": opencv_config,
        "ocr": {k: v for k, v in ocr_config.items() if k != "model_paths"},
        "emit_init_report": emit_init_report,
        "allow_online": allow_online,
        "primary_model_paths_resolved": primary_paths,
        "secondary_model_paths_resolved": secondary_paths,
    }

    _RUNTIME = {
        # Canonical keys
        "primary_engine_name": primary_name,
        "primary_engine": primary_engine,
        "secondary_engine_name": secondary_name if init_secondary else None,
        "secondary_engine": secondary_engine,
        "engines": engines,
        "engine_availability": availability,
        "init_report": init_report,
        "runtime_config": runtime_config_snapshot,
        "config": copy.deepcopy(config),  # prevent external mutation
        # Backward-compat aliases
        "engine_name": primary_name,
        "ocr_engine": primary_engine,
    }
    _RUNTIME_SIGNATURE = signature

    return _RUNTIME




# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------

def get_runtime() -> dict:
    """Get the current runtime singleton. Raises if not initialized."""
    if _RUNTIME is None:
        raise RuntimeError("System not initialized. Call run_s0() first.")
    return _RUNTIME


def get_ocr_engine(engine_name: str = None):
    """
    Get an OCR engine instance by name.

    Args:
        engine_name: Optional explicit engine name ('rapidocr' or 'tesseract').
                     If None, returns the primary engine.
    """
    rt = get_runtime()
    if engine_name is None:
        return rt["primary_engine"]
    return rt["engines"].get(engine_name)


def get_engine_name() -> str:
    """Get the name of the primary engine."""
    return get_runtime()["primary_engine_name"]


def get_runtime_config() -> dict:
    """Get the runtime config snapshot used at initialization."""
    return get_runtime()["runtime_config"]


def get_engine_availability() -> dict:
    """Get per-engine availability for validation / substitution decisions."""
    return get_runtime()["engine_availability"]

# ---------------------------------------------------------------------------
# Standalone debug execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    runtime = initialize_system(config)


    project_dir = Path(__file__).resolve().parent.parent
    debug_dir = project_dir / "debug" 
    debug_dir.mkdir(parents=True, exist_ok=True)
    output_path = debug_dir / "s0_init.json"

    # Print the in-memory init_report. NO files are written.

    with output_path.open("w", encoding="utf-8") as file:
            json.dump(runtime['init_report'], file, indent=2)
    print(f"Saved JSON output to {output_path}")