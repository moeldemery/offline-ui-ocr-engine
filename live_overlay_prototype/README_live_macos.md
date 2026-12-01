# macOS live pipeline debugger (testing prototype)

## Requirements

- macOS 14 (Sonoma) or newer; Python 3.10+ and the project's existing dependencies and local OCR resources.
- PyObjC Cocoa, Quartz, ScreenCaptureKit and ApplicationServices bridges (see requirements_live_macos.txt). CPU-only OCR remains the responsibility of S0. Native macOS compositing uses the OS normally.
- Use the existing S0–S5 stage implementations and config.json. The included pipeline_runner.py is unchanged from the Windows prototype; if you already have that exact runner, keep it. If you have since modified the runner, compare interfaces before replacing it.
- No changes to the Windows entry point or detection stages are required. No runtime network calls or screenshot files are introduced here.

## Install and run

Extract the files into the project root (not into a separate package). Use the same virtual environment as the existing pipeline.

```sh
python3 -m pip install -r requirements_live_macos.txt
python3 main_live_macos.py --engine rapidocr
```

Install packages in advance or use local wheels for an offline environment (`pip install --no-index --find-links /path/to/wheels -r requirements_live_macos.txt`). If testing Tesseract, the native executable and desired language resources must already be installed and accessible on PATH.

```sh
python3 main_live_macos.py --engine tesseract
python3 main_live_macos.py --list-monitors
python3 main_live_macos.py --monitor 1 --stage 2 --interval-ms 1000
python3 main_live_macos.py --plain-keys
python3 main_live_macos.py --no-hotkeys
```

Monitor 0 is the primary display; other indices correspond to the listing for the current display arrangement. One display is processed at a time. `--interval-ms` sets a minimum start-to-start interval, not a guaranteed frame rate. Default: live.capture_interval_ms from config.json or 250 ms.

## Permissions

In System Settings > Privacy & Security, grant Screen Recording (called Screen & System Audio Recording on some versions) to the application hosting Python, such as Terminal or your IDE, as identified by macOS. If the first launch requests permission, grant it and restart the host/program. Accessibility permission is needed for optional global keyboard event monitoring. The UI Debug menu-bar item works without keyboard monitoring. Use --no-hotkeys if you prefer not to grant Accessibility. Respect capture restrictions; protected windows may be blank or absent, and the debugger does not attempt to bypass them.

## Controls

Default keyboard shortcuts (Control+Option, not Command):

| Shortcut | Main view | Repeat |
|---|---|---|
| Ctrl+Option+0 | S0 runtime/init | — |
| Ctrl+Option+1 | S1 theme | — |
| Ctrl+Option+2 | S2 grouped OCR | Raw OCR |
| Ctrl+Option+3 | S3 border map | Text mask |
| Ctrl+Option+4 | S4 classification | Geometry candidates |
| Ctrl+Option+5 | S5 states | Hierarchy |
| Ctrl+Option+P | Pause/resume | — |
| Ctrl+Option+H | Hide/show | — |
| Ctrl+Option+T | OCR captions | — |
| Ctrl+Option+Q | Quit | — |

Choose the same actions from the UI Debug menu bar icon if hotkeys are unavailable. Global NSEvent shortcuts are observational: they do not consume the active application's keystrokes, may conflict with other shortcuts, and may be unavailable in secure-input contexts. Bare digits are opt-in and still reach the active app. OCR text captions are off initially; enable with T if needed. No general key logging.

## Architecture

- Main AppKit thread: transparent, click-through overlay window and menu; asynchronous ScreenCaptureKit screenshot requests; stage selection; HUD.
- Single worker: initialize S0 once, convert screenshot to BGR in memory, call existing PipelineRunner.run() sequentially for S1–S5.
- Capture filter excludes the debugger process when possible or its known overlay window; if neither can be found, capture stops. Capture exclusion needs an actual Mac regression test.
- Coordinates stay in screenshot pixels throughout the pipeline. Flipped AppKit view maps to local display points using actual screenshot dimensions and display point dimensions. Display topology/scale changes invalidate current results and require restart. Scaled Retina capture uses requested backing-resolution dimensions, which may differ from physical panel native pixels.
- Only one capture/processing cycle in flight. Stage switching redraws existing results. No screenshot queue or frame history. No screenshot/JSON files written. The capture conversion currently uses an in-memory PNG, adding CPU and temporary memory overhead; capture timing includes this cost.
- Timings: one-time S0, capture+conversion (includes callback/dispatch overhead), S1–S5 wall-clock, total pipeline, last paint duration, frame age and measured completed-frame rate. Paint duration is not presentation latency.
- Fatal capture errors stop the loop; restart after resolving permissions/display errors. Quit may wait for active OCR to finish.

## Tests

```sh
python3 -m unittest -v test_live_macos test_live_pipeline
python3 main_live_macos.py --image snapshot1.png --engine tesseract
```

Validation here: all 10 portable tests passed with the latest supplied S0–S5 modules; live Tesseract image smoke test succeeded (2048 x 1226, S1–S5 872.2 ms in Linux). Native AppKit, ScreenCaptureKit, shortcut permission behavior, fullscreen/Spaces behavior, real Retina mapping, capture exclusion, native RapidOCR and resource consumption have not been tested on macOS.

### First Mac acceptance checks

1. Start with a synthetic form and S2 view. Confirm OCR boxes align at display center and corners, including on Retina.
2. Switch S3, S4 and S5. Confirm the overlay is click-through and the underlying app stays focused.
3. Run several iterations; confirm OCR does not recognize the HUD/captions and geometry does not detect overlay outlines. If contamination occurs, quit and report it; no hide-capture fallback is implemented in this prototype.
4. Check menu controls and shortcuts. Pause/resume, hide/show, toggle captions and quit. On a second monitor, repeat coordinate checks.
5. Measure live CPU/RAM on your machine, including capture and paint overhead. The 1 GB / 1–2 s goals are not verified for macOS. Fullscreen Spaces, display changes, protected Citrix windows and permission behavior may differ by system.

This is a test tool, not a production-ready Mac port or action engine. Existing S4/S5 recognition limitations are unchanged.

### Accessibility binding compatibility

Global hotkeys use `ApplicationServices.AXIsProcessTrusted` (not assumed to be exported by Quartz). If the optional binding or keyboard monitor is unavailable, the debugger continues with menu controls. Install `pyobjc-framework-ApplicationServices` in the same Python environment to enable the permission check. Use `--no-hotkeys` to bypass global keyboard monitoring.
