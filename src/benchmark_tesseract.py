#!/usr/bin/env python3
"""
Benchmark script for Tesseract OCR.
Run with: python -m src.benchmark_tesseract
"""
import os
import time
import json
import sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from src.s2_ocr_text_height import run_ocr_stage
from src.s0_initialization import initialize_system


def run_benchmark(image_path, num_warm_runs=3):
    """Run Tesseract benchmark on the given image."""
    # Load config and initialize system
    config_path = Path(__file__).resolve().parent.parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    initialize_system(config)

    # Load image
    with Image.open(image_path) as pil_img:
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    debug_dir = Path(__file__).resolve().parent.parent / "debug" / Path(image_path).stem
    debug_dir.mkdir(parents=True, exist_ok=True)

    output_json_path = debug_dir / f"benchmark_tesseract_{Path(image_path).stem}.json"
    output_vis_path = debug_dir / f"benchmark_tesseract_{Path(image_path).stem}.png"

    # First run
    print("Running first run...")
    start = time.perf_counter()
    result = run_ocr_stage(
        bgr,
        engine_name="tesseract",
        save_debug_image=True,
        debug_image_path=output_vis_path,
    )
    first_time = time.perf_counter() - start

    print(f"First run: {first_time:.3f}s")
    print(f"  Observations: {result['observation_count']}")
    print(f"  Phrases: {result['phrase_count']}")
    print(f"  Text height: {result['text_height']}px ({result['text_height_source']})")
    print(f"  Timings: {result['timings']}")

    # Warm runs
    warm_times = []
    print(f"\nRunning {num_warm_runs} warm runs...")
    for i in range(num_warm_runs):
        warm_start = time.perf_counter()
        result = run_ocr_stage(
            bgr,
            engine_name="tesseract",
            save_debug_image=False,
        )
        warm_time = time.perf_counter() - warm_start
        warm_times.append(warm_time)
        print(f"  Warm run {i+1}: {warm_time:.3f}s (observations: {result['observation_count']})")

    avg_warm = sum(warm_times) / len(warm_times)
    print(f"\nAverage warm run: {avg_warm:.3f}s")

    # Save results
    benchmark_data = {
        "engine": "tesseract",
        "image": str(image_path),
        "first_run_seconds": round(first_time, 4),
        "warm_runs_seconds": [round(t, 4) for t in warm_times],
        "avg_warm_seconds": round(avg_warm, 4),
        "observation_count": result["observation_count"],
        "phrase_count": result["phrase_count"],
        "text_height": result["text_height"],
        "text_height_source": result["text_height_source"],
        "full_text": result["full_text"],
    }

    output_json_path.write_text(
        json.dumps(benchmark_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved benchmark JSON to {output_json_path}")
    print(f"Saved visualization to {output_vis_path}")

    return benchmark_data


if __name__ == "__main__":
    image_path = "snapshot1.png"
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    run_benchmark(image_path)