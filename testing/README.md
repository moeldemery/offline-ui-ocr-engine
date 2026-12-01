# Tests

Run the unit tests from the project root:

```sh
python3 -m pytest testing/ -q
```

Install the development formatter and format S4 geometry with Black:

```sh
python3 -m pip install -r requirements-dev.txt
python3 -m black src/s4_modules/s4_geometry.py
```

The OCR smoke scripts are manual checks and are not collected by pytest:

```sh
python3 testing/rapid_ocr_smoke.py
python3 testing/tesseract_ocr_smoke.py
```

They require `snapshot1.png` / `snapshot2.png` in the project root and the corresponding OCR engine.
