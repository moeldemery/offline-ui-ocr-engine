# Tests

Run the unit tests from the project root:

```sh
python3 -m pytest testing/ -q
```

The OCR smoke scripts are manual checks and are not collected by pytest:

```sh
python3 testing/rapid_ocr_smoke.py
python3 testing/tesseract_ocr_smoke.py
```

They require `snapshot1.png` / `snapshot2.png` in the project root and the corresponding OCR engine.
