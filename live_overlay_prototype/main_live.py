"""Windows primary-monitor live debug overlay. See README_live.md.

Ctrl+Alt+0..5 select stage; pressing same key cycles stage views.
Ctrl+Alt+P pause, Ctrl+Alt+H hide/show, Ctrl+Alt+T text, Ctrl+Alt+Q quit.
Optional --plain-keys reserves bare 0..5 system-wide (not recommended).
"""
import argparse
import ctypes as C
from ctypes import wintypes as W
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue, Empty
from threading import Event, Thread
from time import perf_counter
import sys

# Set process DPI awareness BEFORE creating windows or importing screen APIs.
def setup_windows():
    if sys.platform != "win32":
        raise RuntimeError("Live desktop mode requires Windows; use --image for a headless test.")
    user = C.WinDLL("user32", use_last_error=True)
    try:
        fn = user.SetProcessDpiAwarenessContext
        fn.argtypes = [C.c_void_p]
        fn.restype = W.BOOL
        if not fn(C.c_void_p(-4)):
            # Already set is possible. Still require per-monitor awareness below if available.
            try:
                get = user.GetThreadDpiAwarenessContext
                get.restype = C.c_void_p
                awareness = user.GetAwarenessFromDpiAwarenessContext
                awareness.argtypes = [C.c_void_p]
                awareness.restype = C.c_int
                if awareness(get()) != 2:
                    raise RuntimeError("Per-monitor DPI awareness not established.")
            except AttributeError:
                raise RuntimeError("Cannot verify DPI awareness.")
    except AttributeError:
        # Older Windows: system-DPI awareness, primary-monitor only.
        if not user.SetProcessDPIAware() and not user.IsProcessDPIAware():
            raise RuntimeError("Cannot establish DPI awareness.")
    return user


def hotkey_loop(user, commands, stop, plain):
    registered = []
    # Register only these shortcuts, never log or hook arbitrary keyboard input.
    MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 1, 2, 0x4000
    user.RegisterHotKey.argtypes = [W.HWND, C.c_int, W.UINT, W.UINT]
    user.UnregisterHotKey.argtypes = [W.HWND, C.c_int]
    user.PeekMessageW.argtypes = [C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT]
    try:
        for i, key in enumerate("012345PHTQ", 1):
            mods = MOD_NOREPEAT | (0 if plain and key.isdigit() else MOD_ALT | MOD_CONTROL)
            if user.RegisterHotKey(None, i, mods, ord(key)):
                registered.append(i)
            else:
                commands.put(("hotkey_error", key))
        if len(registered) != 10:
            commands.put(("fatal", "Shortcut registration incomplete; release conflicting shortcuts and restart."))
            return
        msg = W.MSG()
        while not stop.is_set():
            while user.PeekMessageW(C.byref(msg), None, 0, 0, 1):
                if msg.message == 0x0312:  # WM_HOTKEY
                    commands.put(("key", "012345PHTQ"[int(msg.wParam)-1]))
            stop.wait(0.025)
    finally:
        for i in registered:
            user.UnregisterHotKey(None, i)


class Overlay:
    KEY = "#010203"
    COLORS = {"text_input":"#009fff", "date_input":"#ffcf00", "dropdown":"#ff55ff",
              "button":"#52ff6a", "checkbox":"#00e5e5", "radio":"#ffa000",
              "tab":"#ff91cd", "group_box":"#ff9877", "panel":"#aaaaaa",
              "label":"#55f2ad", "unknown_control":"#bcbcbc"}
    VIEWS = {0:["Runtime"], 1:["Theme"], 2:["OCR phrases", "Raw OCR"],
             3:["Border map", "Text mask"], 4:["Classified elements", "Candidates"],
             5:["States", "Hierarchy"]}

    def __init__(self, user, config, interval_ms, plain):
        import tkinter as tk
        from PIL import ImageGrab, Image, ImageTk
        import cv2, numpy as np
        from pipeline_runner import PipelineRunner
        self.tk, self.ImageGrab, self.Image, self.ImageTk = tk, ImageGrab, Image, ImageTk
        self.cv, self.np = cv2, np
        self.user, self.config, self.interval_ms = user, config, interval_ms
        self.stop, self.commands = Event(), SimpleQueue()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")
        self.runner = None  # Construct only on the same thread that calls inference.
        self.result = None
        self.future = self.executor.submit(PipelineRunner, config)
        self.initializing = True
        self.paused = self.hidden = self.capturing = self.closed = False
        self.stage, self.view = 5, 0
        self.plain_keys = plain
        self.show_text = True
        self.photo = None
        self.error = None
        self.draw_ms = 0.0
        self.capture_started = 0.0
        self.next_capture = 0.0
        self.period_ms = None
        self.previous_stamp = None
        self.width, self.height = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
        self.root = tk.Tk()
        self.root.title("UI pipeline live debug")
        self.root.overrideredirect(True)
        self.root.geometry(f"{self.width}x{self.height}+0+0")
        self.root.configure(bg=self.KEY)
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", self.KEY)
        self.canvas = tk.Canvas(self.root, bg=self.KEY, highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.update_idletasks()
        # Tk's winfo_id can refer to an inner HWND. Use the actual top-level wrapper.
        user.GetAncestor.argtypes = [W.HWND, W.UINT]
        user.GetAncestor.restype = W.HWND
        self.hwnd = user.GetAncestor(self.root.winfo_id(), 2) or self.root.winfo_id()
        get = getattr(user, "GetWindowLongPtrW", user.GetWindowLongW)
        put = getattr(user, "SetWindowLongPtrW", user.SetWindowLongW)
        get.argtypes, get.restype = [W.HWND, C.c_int], C.c_ssize_t
        put.argtypes, put.restype = [W.HWND, C.c_int, C.c_ssize_t], C.c_ssize_t
        flags = get(self.hwnd, -20)
        # Layered + mouse-through + no activation + no taskbar button.
        flags |= 0x80000 | 0x20 | 0x08000000 | 0x80
        C.set_last_error(0)
        if not put(self.hwnd, -20, flags) and C.get_last_error():
            raise C.WinError(C.get_last_error())
        user.ShowWindow.argtypes = [W.HWND, C.c_int]
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.hotkeys = Thread(target=hotkey_loop, args=(user, self.commands, self.stop, plain), daemon=True)
        self.hotkeys.start()
        self.draw()
        self.root.after(25, self.tick)

    def visibility(self):
        # Native show without activation; do not steal focus from the Citrix client.
        self.user.ShowWindow(self.hwnd, 0 if self.hidden or self.capturing else 4)

    def close(self):
        if not self.closed:
            self.closed = True
            self.stop.set()
            self.root.destroy()

    def handle_key(self, key):
        if key.isdigit():
            stage = int(key)
            self.view = ((self.view + 1) % len(self.VIEWS[stage])) if stage == self.stage else 0
            self.stage = stage
        elif key == "P":
            self.paused = not self.paused
        elif key == "H":
            self.hidden = not self.hidden
            self.visibility()
        elif key == "T":
            self.show_text = not self.show_text
        elif key == "Q":
            self.close()
            return
        self.draw()

    def tick(self):
        if self.closed:
            return
        while True:
            try:
                kind, value = self.commands.get_nowait()
            except Empty:
                break
            if kind == "key":
                self.handle_key(value)
            elif kind == "fatal":
                print(value, file=sys.stderr)
                self.close()
            else:
                print(f"Cannot register shortcut {value}", file=sys.stderr)
            if self.closed:
                return
        if self.future is not None and self.future.done():
            try:
                value = self.future.result()
                if self.initializing:
                    self.runner = value
                    self.initializing = False
                else:
                    self.result = value
                    self.error = value.error
                    if self.previous_stamp is not None:
                        self.period_ms = (value.captured_at - self.previous_stamp) * 1000
                    self.previous_stamp = value.captured_at
            except Exception as exc:
                self.error = f"{'Initialization' if self.initializing else 'Frame processing'} failed: {type(exc).__name__}"
                self.paused = True
                self.initializing = False
                print(self.error, file=sys.stderr)
                if self.runner is None:
                    print(str(exc), file=sys.stderr)  # S0 error only; no screen content yet.
            self.future = None
            self.draw()
        if (self.runner is not None and self.future is None and not self.capturing and not self.paused
                and perf_counter() >= self.next_capture):
            # Always exclude our own overlay by hiding it before capture. The delay is a
            # conservative fallback, not an absolute compositor/backend guarantee.
            self.capturing = True
            self.visibility()
            self.capture_started = perf_counter()
            self.root.after(35, self.capture)
        self.update_hud()
        self.root.after(50, self.tick)

    def capture(self):
        if self.closed:
            return
        try:
            if self.paused:
                return
            try:
                C.WinDLL("dwmapi").DwmFlush()
            except OSError:
                pass
            if (self.user.GetSystemMetrics(0), self.user.GetSystemMetrics(1)) != (self.width, self.height):
                raise RuntimeError("Display dimensions changed; restart overlay")
            capture_start = perf_counter()
            with self.ImageGrab.grab(all_screens=False) as image:
                captured_at = perf_counter()
                if image.size != (self.width, self.height):
                    raise RuntimeError("Capture geometry does not match overlay")
                bgr = self.cv.cvtColor(self.np.asarray(image.convert("RGB")), self.cv.COLOR_RGB2BGR)
            capture_ms = (perf_counter() - capture_start) * 1000
            self.next_capture = self.capture_started + self.interval_ms / 1000
            if not self.paused:
                self.future = self.executor.submit(self.runner.run, bgr, captured_at, capture_ms)
        except Exception as exc:
            self.error = f"Capture failed: {type(exc).__name__}; check display geometry/permissions and restart."
            self.paused = True
            self.result = None
            self.draw()
        finally:
            self.capturing = False
            self.visibility()

    def text_caption(self, item):
        if not self.show_text:
            return ""
        value = item.get("text") or ""
        value = " ".join(str(value).split())
        return ": " + (value[:57] + "…" if len(value) > 57 else value) if value else ""

    def box(self, item, color, caption=""):
        b = item.get("bbox")
        if not b or len(b) != 4:
            return
        x, y, w, h = b
        self.canvas.create_rectangle(x, y, x+w, y+h, outline=color, width=2, tags="evidence")
        if caption:
            self.canvas.create_text(x, max(0, y-2), text=caption, anchor="sw" if y>14 else "nw",
                                    fill=color, font=("Segoe UI", 9, "bold"), tags="evidence")

    def draw(self):
        if self.closed:
            return
        started = perf_counter()
        self.canvas.delete("all")
        self.photo = None
        r = self.result
        data = r.stages.get(self.stage) if r else None
        if data and self.stage == 2:
            items = data["raw_items" if self.view else "phrase_items"]
            for i, item in enumerate(items):
                self.box(item, "#66ff66" if self.view else "#2beaff", f"{'R' if self.view else 'P'}{i}" + self.text_caption(item))
        elif data and self.stage == 3:
            mask = data["text_mask" if self.view else "border_img"]
            if mask is not None:
                # Transparent pixels are the exact color-key; display only mask pixels.
                palette = self.np.zeros((256, 3), dtype=self.np.uint8)
                palette[:] = (1, 2, 3)
                palette[1:] = (255, 190, 50) if self.view else (30, 230, 255)
                rgb = palette[mask]
                self.photo = self.ImageTk.PhotoImage(self.Image.fromarray(rgb))
                self.canvas.create_image(0, 0, anchor="nw", image=self.photo, tags="evidence")
        elif data and self.stage in (4, 5):
            items = data["candidates"] if self.stage == 4 and self.view else data["elements"]
            for item in items:
                typ = item.get("type", "unknown")
                ident = item.get("candidate_id" if self.stage==4 and self.view else "element_id", "?")
                suffix = f" [{item.get('state', 'unknown')}]" if self.stage == 5 else ""
                self.box(item, self.COLORS.get(typ, "#ffe66a"), f"{ident} {typ}{suffix}")
            if self.stage == 5 and self.view:
                by_id = {e["element_id"]: e for e in items}
                for e in items:
                    p = by_id.get(e.get("parent_id"))
                    if p:
                        def center(el):
                            x,y,w,h = el["bbox"]
                            return x+w/2, y+h/2
                        self.canvas.create_line(*center(p), *center(e), fill="#ffb43b", arrow="last", tags="evidence")
        self.draw_ms = (perf_counter() - started) * 1000
        self.update_hud()

    def update_hud(self):
        if self.closed:
            return
        self.canvas.delete("hud")
        r = self.result
        title = f"LIVE DEBUG  |  S{self.stage} {self.VIEWS[self.stage][self.view]}"
        mode = "PAUSED" if self.paused else ("STARTING" if self.initializing else "PROCESSING" if self.future else "LIVE")
        lines = [title, f"{mode} | {self.width} x {self.height}"]
        if self.runner:
            lines.append(f"{self.runner.engine} | S0 init {self.runner.init_ms:.1f} ms (once)")
        if r:
            age = (perf_counter() - r.captured_at) * 1000
            lines.append(f"Frame {r.frame_id} | age {age/1000:.2f} s")
            lines.append(f"Capture {r.capture_ms:.1f} ms | Pipeline {r.processing_ms:.1f} ms")
            for number, name in [(1,"Theme"),(2,"OCR"),(3,"Preprocess"),(4,"Classify"),(5,"States")]:
                t = r.timings_ms.get(number)
                status = "not run" if t is None else f"{t:.1f} ms" + (" (failed)" if number not in r.stages else "")
                lines.append(f"S{number} {name:12s} {status}")
            fps = 1000/self.period_ms if self.period_ms and self.period_ms > 0 else None
            lines.append(f"Draw submit {self.draw_ms:.1f} ms" + (f" | {fps:.2f} frames/s" if fps else ""))
            data = r.stages.get(self.stage)
            if self.stage == 0 and self.runner:
                report = self.runner.runtime["init_report"]
                opencv = report.get("opencv", {})
                lines.append(f"OpenCV {opencv.get('version', '?')} | threads {opencv.get('num_threads', '?')}")
                lines.append(f"OpenCL {opencv.get('use_opencl', '?')} (reported)")
            elif self.stage == 1 and data:
                lines.append(f"{data['detected_theme']} | median luma {data['median_luma']}")
            elif self.stage == 2 and data:
                lines.append(f"Raw {len(data['raw_items'])} | phrases {len(data['phrase_items'])} | height {data['text_height']} px")
            elif self.stage == 3 and data and self.view and data.get("text_mask") is None:
                lines.append("Text mask disabled in configuration")
            elif self.stage == 4 and data:
                lines.append(f"Candidates {len(data['candidates'])} | elements {len(data['elements'])}")
            elif self.stage == 5 and data:
                lines.append(f"Elements {len(data['elements'])}")
            elif self.stage > 0 and data is None:
                lines.append("Selected stage unavailable for this frame")
        if self.error:
            lines.append(self.error)
        lines.extend([("0–5" if self.plain_keys else "Ctrl+Alt+0–5") + ": view (repeat: alternate)", "Ctrl+Alt+P pause | H hide | T OCR text | Q quit"])
        t = self.canvas.create_text(self.width-12, 12, text="\n".join(lines), anchor="ne",
                                    fill="#ffffff", font=("Consolas", 10), tags="hud")
        x0,y0,x1,y1 = self.canvas.bbox(t)
        bg = self.canvas.create_rectangle(x0-8,y0-7,x1+8,y1+7,fill="#202933",outline="#526574",tags="hud")
        self.canvas.tag_lower(bg,t)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.stop.set()
            self.hotkeys.join(timeout=1)
            self.executor.shutdown(wait=True, cancel_futures=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_dir))
    p.add_argument("--config", type=Path, default=project_dir / "config.json")
    p.add_argument("--engine", choices=["rapidocr", "tesseract"])
    p.add_argument("--interval-ms", type=int, default=None, help="Minimum capture-start interval, not guaranteed frame rate")
    p.add_argument("--plain-keys", action="store_true", help="Reserve bare 0..5 globally; may interfere with typing")
    p.add_argument("--image", type=Path, help="Run one image without the Windows overlay (smoke test)")
    args = p.parse_args()
    user = setup_windows() if args.image is None else None
    from pipeline_runner import load_config, PipelineRunner
    cfg = load_config(args.config, args.engine)
    interval = args.interval_ms if args.interval_ms is not None else cfg.get("live", {}).get("capture_interval_ms", 250)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 50:
        p.error("capture interval must be an integer >= 50 ms")
    if args.image is not None:
        import cv2
        t = perf_counter()
        image = cv2.imread(str(args.image))
        if image is None:
            raise SystemExit("Cannot read image")
        stamp = perf_counter()
        runner = PipelineRunner(cfg)
        r = runner.run(image, stamp, (stamp-t)*1000)
        print(f"{r.width}x{r.height} | engine {r.engine} | S0 {r.init_ms:.1f} ms")
        for n, elapsed in r.timings_ms.items():
            print(f"S{n}: {elapsed:.1f} ms | {'ok' if n in r.stages else 'failed'}")
        print(f"Pipeline {r.processing_ms:.1f} ms")
        if r.error:
            raise SystemExit(r.error)
        return
    if args.plain_keys:
        print("WARNING: bare 0–5 are reserved globally while this program runs.")
    Overlay(user, cfg, interval, args.plain_keys).run()


if __name__ == "__main__":
    main()
