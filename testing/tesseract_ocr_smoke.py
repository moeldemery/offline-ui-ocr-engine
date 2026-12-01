"""Manual Tesseract OCR smoke test using snapshot2.png."""
import os
import time
import json
import cv2
import pytesseract
from pytesseract import Output

img_path = "snapshot2.png"
base_name = os.path.splitext(os.path.basename(img_path))[0]
output_path = f"debug/ocr_Tesseract_{os.path.basename(img_path)}"
output_json_path = f"debug/ocr_Tesseract_{base_name}.json"

# 1. Load the image with OpenCV
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Could not load image at '{img_path}'")

# 2. Run OCR and measure only Tesseract execution time
start_time = time.perf_counter()
data = pytesseract.image_to_data(img, output_type=Output.DICT)
#data = pytesseract.image_to_data(img, lang='deu', output_type=Output.DICT)
elapsed_time = time.perf_counter() - start_time

print(f"Elapsed time: {elapsed_time:.3f} s")

# 3. Draw bounding boxes, collect filtered text, and build JSON structure
boxed_img = img.copy()
extracted_words = []
detections = []

n_boxes = len(data["text"])
for i in range(n_boxes):
    word = data["text"][i].strip()
    conf = float(data["conf"][i])
    if word and conf > 40:  # Filter out low-confidence noise
        extracted_words.append(word)
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        detections.append({
            "text": word,
            "confidence": round(conf / 100.0, 4),  # Normalized 0.0-1.0 to match RapidOCR/PaddleOCR
            "box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        })

ocr_data = {
    "engine": "Tesseract",
    "image": img_path,
    "elapsed_seconds": round(elapsed_time, 4),
    "full_text": " ".join(extracted_words),
    "detections": detections
}

# 4. Create the output directory if it doesn't exist, then save image and JSON
os.makedirs(os.path.dirname(output_path), exist_ok=True)
cv2.imwrite(output_path, boxed_img)

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(ocr_data, f, ensure_ascii=False, indent=2)

print(f"Saved JSON output to {output_json_path}")
