# Offline UI OCR Engine

An offline pipeline for detecting and describing user-interface elements in screenshots. It combines local OCR, image preprocessing, geometry and classification, state inference, and graph output.

## Run

From the project root:

```sh
python3 main.py --help
python3 main.py path/to/screenshot.png
```

Configure the OCR engine and pipeline options in `config.json`. OCR models and any required language resources must be available locally.

## Test

```sh
python3 -m pytest testing/ -q
```
