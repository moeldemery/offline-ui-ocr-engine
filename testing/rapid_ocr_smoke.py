"""Manual RapidOCR smoke test using snapshot1.png."""
import time
from rapidocr import RapidOCR
import json
import os

# 1. Initialize RapidOCR (models load here)
engine = RapidOCR(params={"Global.use_cls": False})

img_path = "snapshot1.png"
os.makedirs("debug", exist_ok=True)
output_path = f"debug/ocr_RapidOCR_{img_path}"
output_json_path = f"debug/ocr_RapidOCR_{img_path.replace('.', '_')}.json"




# Timed run (no tracemalloc overhead)
start_time = time.perf_counter()
result = engine(img_path)
elapsed_time = time.perf_counter() - start_time


# Print OCR results plus timing stats
print(f"Elapsed time: {elapsed_time:.3f} s")
print(f"Detected {len(result.txts or [])} text lines")
print("Stage breakdown [det, cls, rec]:", getattr(result, "elapse_list", result.elapse))


# 4. Print each detected line with its confidence score



ocr_data = {
    "image": img_path,
    "elapsed_seconds": round(elapsed_time, 3),
    "items": []
}

if result.txts:
    # result.boxes is a numpy array of shape (N, 4, 2); convert to standard Python list for JSON
    boxes = result.boxes.tolist() if result.boxes is not None else [None] * len(result.txts)

    for text, score, box in zip(result.txts, result.scores, boxes):
        print(f"{text}  (confidence: {score:.2f})")
        ocr_data["items"].append({
            "text": text,
            "confidence": round(float(score), 4),
            "box": box  # [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
        })

    # Save visualized image once (moved outside the loop)
    result.vis(output_path)
    print("Saved annotated image to debug/ocr_result2.jpg")
else:
    print("No text detected.")


with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(ocr_data, f, ensure_ascii=False, indent=2)

print(f"Saved JSON output to {output_json_path}")
