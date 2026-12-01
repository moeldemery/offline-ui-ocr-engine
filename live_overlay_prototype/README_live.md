# Live S0–S5 desktop debugger (Windows prototype)

Copy `main_live.py`, `pipeline_runner.py` and optionally `test_live_pipeline.py` into the project root next to `config.json`. Keep the existing stage source in `src/`; the S4 implementation and `s4_modules` package are there. The live entry point adds the project root to the import path and imports stage code from `src`. When `main.py` is available, have it reuse `PipelineRunner` (or adapt this runner to the shared orchestrator) rather than maintaining two independent pipelines.

## Run

```powershell
python main_live.py
python main_live.py --engine tesseract
python main_live.py --interval-ms 1000
python main_live.py --plain-keys
python main_live.py --image snapshot1.png --engine tesseract
python -m unittest -v test_live_pipeline
```

Uses the project's installed Python, Pillow (ImageGrab and ImageTk), NumPy, OpenCV, configured OCR backend, Tkinter and Windows APIs through ctypes. No new pip dependencies are introduced. Tkinter must be available in the Python installation. No network service is used by this entry point; upstream model loading/offline guarantees depend on S0. Select the local OCR engine via configuration or the explicit override.

## Controls

- Ctrl+Alt+0: S0 runtime diagnostics; initialization timing is measured once.
- Ctrl+Alt+1: S1 theme diagnostics.
- Ctrl+Alt+2: S2 OCR phrases; repeat to show raw observations.
- Ctrl+Alt+3: S3 border map; repeat to show text-mask pixels (if enabled).
- Ctrl+Alt+4: S4 classified elements; repeat to show geometry candidates.
- Ctrl+Alt+5: S5 UI states; repeat to show hierarchy links.
- Ctrl+Alt+P: pause/resume new captures (an in-flight frame can finish).
- Ctrl+Alt+H: hide/show overlay without stopping processing.
- Ctrl+Alt+T: toggle recognized OCR text captions.
- Ctrl+Alt+Q: stop captures and close; current inference may need to finish before process exits.

The `--plain-keys` option reserves digits 0–5 globally. This can prevent typing those digits into the underlying application, so prefer the default chord. The tool registers only these hotkeys, not a general keyboard hook.

## Processing design

S0 initializes once on a single worker. On each iteration, hide the overlay, wait briefly for compositor updates, capture the whole primary screen using Pillow, restore the overlay, then run S1–S5 on the same captured image. Only one frame is in flight; no capture backlog or unbounded history. Retain the latest frame's stage results (not its screenshot). Switch views without recomputing OCR. Display frame age and measured capture, stage, pipeline, and drawing submission times. Capture-start interval is a lower bound, not an FPS guarantee. Drawing submission excludes compositor presentation; the capture metric excludes the pre-capture hiding/settling interval.

S2 debug writes and S3 debug writes are disabled. The runner passes results in memory. It isolates current S4 mutations using deep copies of the OCR observations. It preserves current geometry calibration (`text_height`) and uses the existing S3 scale default unless an explicit `s3_preprocess.scale` is provided. It maps the existing S1 and S5 config naming mismatches locally. No stage algorithms are modified. S5 and S4 state/classification errors may still be visible. An error in one stage preserves completed earlier stages of that same frame, with later stages marked unavailable. No OCR text is written to the console or files. OCR captions are local and optional; use synthetic or explicitly authorized screens, especially when working with patient information.

Optional configuration in the existing config.json:

```json
{"live": {"capture_interval_ms": 250}}
```

## Verified in the review environment

- Syntax compilation passed.
- One headless full-pipeline run with actual Tesseract and the supplied current stage sources on the 2048×1226 reference image: S0 47.2 ms, S1 12.1 ms, S2 642.5 ms, S3 24.4 ms, S4 26.4 ms, S5 3.8 ms, pipeline 709.3 ms (excludes initialization, file loading and overlay drawing). Single local smoke test; not a target-machine performance guarantee.
- Four runner tests passed with a mocked RapidOCR engine: repeated frame reuse, isolation of S4 input mutations, successful empty OCR, and stage failure isolation. Tests use actual supplied stage implementations other than mocked initialization/backend.

## Windows acceptance tests (not executed here)

This is a prototype, not a validated Windows deployment. The review environment is Linux/headless. On your Windows/Citrix machine:

1. Verify the overlay remains topmost, does not take focus, and allows mouse clicks through the colored boxes and timing HUD.
2. Verify that every next screenshot excludes the overlay (including HUD), with no ghost boxes or self-detection. The prototype hides the overlay for capture and waits/flushes; this may flicker and is not guaranteed for every capture backend. If it fails, stop and fix capture before trusting results. A future alternative is Windows capture exclusion on compatible versions, after verifying the capture backend produces the underlying pixels.
3. Test 100%, 125%, 150% and 200% DPI, application zoom, low and high resolutions. The prototype targets only the primary display; multi-monitor and resolution changes are deferred. Restart if display resolution changes.
4. Check shortcut registration, rapid stage changes during OCR, pause, hide and shutdown. Test with the real local OCR resources. Do not override Citrix or OS restrictions that prohibit capture.
5. Measure peak memory including the overlay and OCR child processes. Verify actual offline CPU-only execution and the 1 GB/1–2 s objectives. The overlay's mask visualization allocates temporary image buffers. No resource guarantee is made.
6. Inspect actual states and labels on multiple screens. The smoke tests establish execution, not S4/S5 recognition correctness.

No existing project files were modified.
