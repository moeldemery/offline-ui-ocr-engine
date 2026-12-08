#!/usr/bin/env python3
"""
Benchmark script for RapidOCR.
Run with: python -m src.benchmark_rapidocr
Measures cold initialization, warm inference, memory, and per-stage latency.
"""
import os
import time
import json
import sys
import gc
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from src.s2_ocr_text_height import run_ocr_stage
from src.s0_initialization import initialize_system, get_runtime


def run_benchmark(image_path, num_warm_runs=5, num_measurement_runs=10):
    """Run RapidOCR benchmark on the given image."""
    # Load config and initialize system
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Initialize system (cold initialization)
    print("Initializing system (cold)...")
    init_start = time.perf_counter()
    runtime = initialize_system(config)
    init_time = time.perf_counter() - init_start

    # Load image
    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    debug_dir = Path(__file__).resolve().parent.parent / "debug" / Path(image_path).stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    output_json_path = debug_dir / f"benchmark_rapidocr_{Path(image_path).stem}.json"
    output_vis_path = debug_dir / f"benchmark_rapidocr_{Path(image_path).stem}.png"

    # Get runtime info
    rt = get_runtime()
    init_report = rt.get("init_report", {})

    # First inference (includes any lazy loading)
    print("Running first inference (includes any lazy loading)...")
    start = time.perf_counter()
    result = run_ocr_stage(
        bgr,
        engine_name="rapidocr",
        save_debug_image=True,
        debug_image_path=output_vis_path,
    )
    first_time = time.perf_counter() - start

    print(f"First inference: {first_time:.3f}s")
    print(f"  Observations: {result['observation_count']}")
    print(f"  Phrases: {result['phrase_count']}")
    print(f"  Text height: {result['text_height']}px ({result['text_height_source']})")
    print(f"  Timings: {result['timings']}")

    # Warm runs
    warm_times = []
    print(f"\nRunning {num_warm_runs} warm-up runs...")
    for i in range(num_warm_runs):
        warm_start = time.perf_counter()
        result = run_ocr_stage(
            bgr,
            engine_name="rapidocr",
            save_debug_image=False,
        )
        warm_time = time.perf_counter() - warm_start
        warm_times.append(warm_time)
        print(f"  Warm-up {i+1}: {warm_time:.3f}s (observations: {result['observation_count']})")

    # Measurement runs (steady state)
    measurement_times = []
    per_stage_times = []
    print(f"\nRunning {num_measurement_runs} measurement runs...")
    for i in range(num_measurement_runs):
        gc.collect()
        start = time.perf_counter()
        result = run_ocr_stage(
            bgr,
            engine_name="rapidocr",
            save_debug_image=False,
        )
        elapsed = time.perf_counter() - start
        measurement_times.append(elapsed)
        per_stage_times.append(result.get("timings", {}))
        print(f"  Run {i+1}: {elapsed:.3f}s (observations: {result['observation_count']})")

    # Calculate statistics
    measurement_times.sort()
    n = len(measurement_times)
    min_time = measurement_times[0]
    max_time = measurement_times[-1]
    median_time = measurement_times[n // 2]
    p95_idx = int(n * 0.95)
    p95_time = measurement_times[p95_idx] if p95_idx < n else measurement_times[-1]
    avg_time = sum(measurement_times) / n

    # Per-stage averages
    stage_names = ["preprocess_ms", "ocr_inference_ms", "init_and_normalize_ms",
                   "calibration_ms", "grouping_ms", "labeling_ms", "debug_viz_ms", "total_ms"]
    stage_avgs = {}
    for stage in stage_names:
        values = [t.get(stage, 0) for t in per_stage_times if t.get(stage, 0) > 0]
        if values:
            stage_avgs[stage] = sum(values) / len(values)

    # Memory measurement
    try:
        import psutil
        process = psutil.Process()
        mem_mb = process.memory_info().rss / (1024 * 1024)
    except ImportError:
        mem_mb = None

    # Record runtime settings
    runtime_settings = {
        "ocr_engine": "rapidocr",
        "opencv_threads": rt.get("runtime_config", {}).get("opencv", {}).get("num_threads"),
        "opencv_opencl": rt.get("runtime_config", {}).get("opencv", {}).get("use_opencl"),
        "intra_op_threads": rt.get("runtime_config", {}).get("ocr", {}).get("intra_op_threads"),
        "inter_op_threads": rt.get("runtime_config", {}).get("ocr", {}).get("inter_op_threads"),
        "rec_batch_num": rt.get("runtime_config", {}).get("ocr", {}).get("rec_batch_num"),
        "use_orientation_cls": rt.get("runtime_config", {}).get("ocr", {}).get("use_orientation_cls"),
        "model_paths": rt.get("runtime_config", {}).get("model_paths_resolved", {}),
    }

    print(f"\nCold initialization: {init_report.get('init_time_seconds', 0):.3f}s")
    print(f"First inference: {first_time:.3f}s")
    print(f"Warm-up runs: {[round(t, 3) for t in warm_times]}")
    print(f"\nMeasurement runs ({num_measurement_runs}):")
    print(f"  Min: {min_time:.3f}s")
    print(f"  Median: {median_time:.3f}s")
    print(f"  Max: {max_time:.3f}s")
    print(f"  P95: {p95_time:.3f}s")
    print(f"  Avg: {avg_time:.3f}s")
    if stage_avgs:
        print(f"\nPer-stage averages (ms):")
        for stage, avg in stage_avgs.items():
            print(f"  {stage}: {avg:.1f}")
    if mem_mb:
        print(f"\nPeak RSS: {mem_mb:.1f} MB")

    # Save results
    benchmark_data = {
        "engine": "rapidocr",
        "image": str(image_path),
        "image_dimensions": {"width": bgr.shape[1], "height": bgr.shape[0]},
        "cold_initialization_seconds": init_report.get("init_time_seconds"),
        "first_inference_seconds": round(first_time, 4),
        "warmup_runs_seconds": [round(t, 4) for t in warm_times],
        "measurement_runs_seconds": [round(t, 4) for t in measurement_times],
        "statistics": {
            "min_seconds": round(min_time, 4),
            "median_seconds": round(median_time, 4),
            "max_seconds": round(max_time, 4),
            "p95_seconds": round(p95_time, 4),
            "avg_seconds": round(avg_time, 4),
        },
        "per_stage_averages_ms": {k: round(v, 1) for k, v in stage_avgs.items()},
        "runtime_settings": runtime_settings,
        "init_report": init_report,
        "observation_count": result["observation_count"],
        "phrase_count": result["phrase_count"],
        "text_height": result["text_height"],
        "text_height_source": result["text_height_source"],
        "full_text": result["full_text"],
        "peak_rss_mb": round(mem_mb, 1) if mem_mb else None,
        "environment": {
            "python_version": init_report.get("environment", {}).get("python_version"),
            "numpy_version": init_report.get("environment", {}).get("numpy_version"),
            "opencv_version": init_report.get("opencv", {}).get("version"),
            "onnxruntime_version": init_report.get("library_versions", {}).get("onnxruntime"),
            "rapidocr_version": init_report.get("library_versions", {}).get("rapidocr"),
        }
    }

    output_json_path.write_text(
        json.dumps(benchmark_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved benchmark JSON to {output_json_path}")
    print(f"Saved visualization to {output_vis_path}")

    return benchmark_data


if __name__ == "__main__":
    import json
    image_path = "snapshot1.png"
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    run_benchmark(image_path)