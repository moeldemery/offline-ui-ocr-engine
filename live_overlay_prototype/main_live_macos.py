"""macOS 14+ desktop debugger. Reuses pipeline_runner.py; no Windows imports.

Control+Option+0..5: stage (repeat for alternate). P pause, H hide,
T captions, Q quit with same modifiers. Menu-bar controls always available.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue, Empty
from time import perf_counter
import math
import os
import signal
import sys

VIEWS = (("Runtime",), ("Theme",), ("OCR phrases", "Raw OCR"),
         ("Border map", "Text mask"), ("Classified", "Candidates"),
         ("States", "Hierarchy"))
COLORS = {"text_input": "#009fff", "date_input": "#ffcf00", "dropdown": "#ff55ff",
          "button": "#52ff6a", "checkbox": "#00e5e5", "radio": "#ffa000",
          "tab": "#ff91cd", "group_box": "#ff9877", "panel": "#aaaaaa",
          "label": "#55f2ad", "unknown_control": "#bcbcbc"}


def pixel_rect(bbox, pixel_size, point_size):
    """Image top-left pixels -> flipped view points; no monitor offset needed."""
    if len(bbox) != 4 or len(pixel_size) != 2 or len(point_size) != 2:
        raise ValueError("Invalid geometry")
    x, y, w, h = map(float, bbox)
    pw, ph = pixel_size
    sw, sh = point_size
    if not all(math.isfinite(v) for v in (x,y,w,h,pw,ph,sw,sh)) or min(pw,ph,sw,sh,w,h) <= 0:
        raise ValueError("Invalid geometry")
    if x < 0 or y < 0 or x+w > pw or y+h > ph:
        raise ValueError("Out-of-frame geometry")
    return x*sw/pw, y*sh/ph, w*sw/pw, h*sh/ph


def mask_bgra(mask, text_mask=False):
    import numpy as np
    if mask.dtype != np.uint8 or mask.ndim != 2:
        raise ValueError("Expected uint8 single-channel mask")
    out = np.zeros((*mask.shape, 4), dtype=np.uint8)
    out[mask != 0] = (50,190,255,255) if text_mask else (255,230,30,255)
    return out


def next_view(stage, view, key):
    target = int(key)
    if not 0 <= target < len(VIEWS):
        raise ValueError("Unsupported stage")
    return (target, (view + 1) % len(VIEWS[target]) if target == stage else 0)


def smoke(args, cfg):
    import cv2
    from pipeline_runner import PipelineRunner
    start = perf_counter()
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise SystemExit("Cannot read image")
    capture_ms = (perf_counter()-start)*1000
    runner = PipelineRunner(cfg)
    result = runner.run(bgr, perf_counter(), capture_ms)
    print(f"{result.width}x{result.height} | {result.engine} | S0 {result.init_ms:.1f} ms")
    for i, t in result.timings_ms.items():
        print(f"S{i}: {t:.1f} ms | {'ok' if i in result.stages else 'failed'}")
    print(f"Pipeline {result.processing_ms:.1f} ms")
    if result.error:
        raise SystemExit(result.error)


def accessibility_trusted(quartz):
    """Optional keyboard permission check; missing bindings must not stop capture."""
    try:
        from ApplicationServices import AXIsProcessTrusted
    except (ImportError, AttributeError):
        AXIsProcessTrusted = getattr(quartz, "AXIsProcessTrusted", None)
    if not callable(AXIsProcessTrusted):
        return False
    try:
        return bool(AXIsProcessTrusted())
    except Exception:
        # Accessibility is optional; the menu remains available.
        return False


def run_macos(args, cfg, interval):
    if sys.platform != "darwin":
        raise SystemExit("Live mode requires macOS 14+; use --image for a headless test.")
    import platform
    if int(platform.mac_ver()[0].split('.')[0]) < 14:
        raise SystemExit("macOS 14 (Sonoma) or newer is required for SCScreenshotManager.")
    try:
        import objc
        import AppKit as A
        import Quartz as Q
        import ScreenCaptureKit as SC
        from Foundation import NSObject, NSAttributedString, NSData, NSTimer, NSAutoreleasePool
    except ImportError as exc:
        raise SystemExit("Install dependencies from requirements_live_macos.txt in your project environment.") from exc
    import cv2
    import numpy as np
    from pipeline_runner import PipelineRunner

    def display_id(screen):
        return int(screen.deviceDescription()["NSScreenNumber"])

    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    screens = list(A.NSScreen.screens())
    # Primary display first, regardless of current keyboard focus.
    screens.sort(key=lambda s: display_id(s) != Q.CGMainDisplayID())
    if args.list_monitors:
        for i,s in enumerate(screens):
            f=s.frame()
            print(f"{i}: display {display_id(s)} | {f.size.width:g} x {f.size.height:g} points | scale {s.backingScaleFactor():g}")
        return
    if not 0 <= args.monitor < len(screens):
        raise SystemExit("Invalid monitor index; use --list-monitors.")
    if not Q.CGPreflightScreenCaptureAccess():
        Q.CGRequestScreenCaptureAccess()
        raise SystemExit("Grant Screen Recording permission in System Settings > Privacy & Security, then restart the terminal/IDE and this program.")
    screen = screens[args.monitor]
    did = display_id(screen)

    def signature(s):
        f=s.frame()
        return (display_id(s), f.origin.x, f.origin.y, f.size.width, f.size.height, s.backingScaleFactor())

    initial_sig = signature(screen)
    f = screen.frame()
    points = (f.size.width, f.size.height)
    # Use the display backing resolution, not the logical AppKit coordinates.
    pixels = tuple(round(v*screen.backingScaleFactor()) for v in points)

    def color(hexcolor):
        return A.NSColor.colorWithCalibratedRed_green_blue_alpha_(
            *(int(hexcolor[i:i+2],16)/255 for i in (1,3,5)), 1.0)

    class DebugView(A.NSView):
        def isFlipped(self):
            return True

        def drawRect_(self, dirty):
            started=perf_counter()
            A.NSColor.clearColor().setFill()
            A.NSRectFillUsingOperation(dirty, A.NSCompositingOperationCopy)
            self.controller.paint(self)
            self.controller.draw_ms=(perf_counter()-started)*1000

    class OverlayWindow(A.NSWindow):
        def canBecomeKeyWindow(self):
            return False
        def canBecomeMainWindow(self):
            return False

    class MenuTarget(NSObject):
        def command_(self, sender):
            self.controller.command(str(sender.representedObject()))
        command_ = objc.selector(command_, signature=b"v@:@")

    class Controller:
        def __init__(self):
            self.stage=args.stage; self.view=0; self.paused=False; self.hidden=False
            self.show_text=False; self.closed=False; self.error=None; self.fatal=False
            self.result=None; self.runner=None; self.future=None; self.pending=None
            self.filter=None; self.capture_cfg=None; self.capture_start=0; self.next_capture=0
            self.draw_ms=0.; self.last_redraw=0.; self.period=None; self.last_publish=None; self.mask_image=None
            self.events=SimpleQueue(); self.executor=ThreadPoolExecutor(max_workers=1)
            self.window=OverlayWindow.alloc().initWithContentRect_styleMask_backing_defer_screen_(
                f, A.NSWindowStyleMaskBorderless, A.NSBackingStoreBuffered, False, screen)
            # setFrame uses global AppKit points, including negative secondary-display origins.
            self.window.setFrame_display_(f, False)
            self.window.setOpaque_(False); self.window.setBackgroundColor_(A.NSColor.clearColor())
            self.window.setHasShadow_(False); self.window.setIgnoresMouseEvents_(True)
            self.window.setHidesOnDeactivate_(False); self.window.setReleasedWhenClosed_(False)
            self.window.setLevel_(A.NSFloatingWindowLevel)
            self.window.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces |
                A.NSWindowCollectionBehaviorFullScreenAuxiliary)
            self.canvas=DebugView.alloc().initWithFrame_(A.NSMakeRect(0,0,*points))
            self.canvas.controller=self; self.window.setContentView_(self.canvas)
            self.window.orderFrontRegardless()
            self.target=MenuTarget.alloc().init(); self.target.controller=self
            self.status=A.NSStatusBar.systemStatusBar().statusItemWithLength_(A.NSVariableStatusItemLength)
            self.status.button().setTitle_("UI Debug")
            self.menu=A.NSMenu.alloc().init()
            for i, names in enumerate(VIEWS):
                self.add_menu(f"S{i} — {names[0]}",str(i))
            self.menu.addItem_(A.NSMenuItem.separatorItem())
            for title,key in [("Pause / Resume","P"),("Hide / Show overlay","H"),
                              ("Toggle OCR captions","T"),("Quit","Q")]:
                self.add_menu(title,key)
            self.status.setMenu_(self.menu)
            self.monitors=[]
            if not args.no_hotkeys:
                # Global NSEvent monitors do not consume the original keystroke.
                # Only inspect the configured chords; never log or store other input.
                def key_event(event):
                    if event.isARepeat(): return
                    flags=event.modifierFlags()
                    required=A.NSEventModifierFlagControl | A.NSEventModifierFlagOption
                    relevant=required | A.NSEventModifierFlagCommand | A.NSEventModifierFlagShift
                    if flags & relevant != required and not (args.plain_keys and flags & relevant == 0): return
                    key=str(event.charactersIgnoringModifiers() or "").upper()
                    if flags & relevant == 0 and key not in "012345": return
                    if len(key)==1 and key in "012345PHTQ": self.events.put(("key",key))
                if accessibility_trusted(Q):
                    try:
                        monitor=A.NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(A.NSEventMaskKeyDown,key_event)
                        if monitor is not None: self.monitors.append(monitor)
                    except Exception as exc:
                        print(f"Global keyboard monitor unavailable ({type(exc).__name__}); using menu controls.")
                if not self.monitors:
                    print("Global shortcuts unavailable. Use UI Debug menu; grant Accessibility permission and restart to enable shortcuts.")
            self.future=self.executor.submit(PipelineRunner,cfg)
            self.initializing=True
            self.timer=NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.05,True,lambda timer:self.tick())
            # Continue ticking while a menu is open.
            from Foundation import NSRunLoop, NSRunLoopCommonModes
            NSRunLoop.mainRunLoop().addTimer_forMode_(self.timer,NSRunLoopCommonModes)
            self.pending="content"; self.pending_since=perf_counter()
            SC.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                False,False,lambda content,error:self.events.put(("content",(content,error))))

        def add_menu(self,title,key):
            item=A.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title,"command:","")
            item.setTarget_(self.target); item.setRepresentedObject_(key); self.menu.addItem_(item)

        def command(self,key):
            if self.closed: return
            if key.isdigit(): self.stage,self.view=next_view(self.stage,self.view,key)
            elif key=="P":
                if not self.fatal: self.paused=not self.paused
            elif key=="H":
                self.hidden=not self.hidden
                if self.hidden: self.window.orderOut_(None)
                else: self.window.orderFrontRegardless()
            elif key=="T": self.show_text=not self.show_text
            elif key=="Q": self.close(); return
            self.prepare_mask(); self.canvas.setNeedsDisplay_(True)

        def fail(self,message):
            self.error=message; self.paused=True; self.fatal=True; self.result=None; self.mask_image=None
            # Fatal capture failures require a restart; never reuse stale geometry.
            self.filter=None; self.pending=None
            self.canvas.setNeedsDisplay_(True)
            print(message,file=sys.stderr)

        def configure_capture(self,content,error):
            if error is not None or content is None:
                self.fail("Cannot enumerate capture sources. Check Screen Recording permission."); return
            display=next((d for d in content.displays() if int(d.displayID())==did),None)
            if display is None:
                self.fail("Selected display unavailable; restart."); return
            own=[a for a in content.applications() if int(a.processID())==os.getpid()]
            # Fail closed if our own app/window cannot be found: avoid recursive detection.
            if own:
                self.filter=SC.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(display,own,[])
            else:
                wid=int(self.window.windowNumber())
                windows=[w for w in content.windows() if int(w.windowID())==wid]
                if not windows:
                    self.fail("Cannot exclude overlay from capture; restart."); return
                self.filter=SC.SCContentFilter.alloc().initWithDisplay_excludingWindows_(display,windows)
            self.capture_cfg=SC.SCStreamConfiguration.alloc().init()
            self.capture_cfg.setWidth_(pixels[0]); self.capture_cfg.setHeight_(pixels[1])
            self.capture_cfg.setShowsCursor_(False)

        def process_image(self,image,stamp,started):
            # Encode to memory only. Native image conversion is included in capture time.
            pool=NSAutoreleasePool.alloc().init()
            try:
                rep=A.NSBitmapImageRep.alloc().initWithCGImage_(image)
                data=rep.representationUsingType_properties_(A.NSBitmapImageFileTypePNG,{})
                if data is None: raise ValueError("CGImage conversion failed")
                bgr=cv2.imdecode(np.frombuffer(bytes(data),dtype=np.uint8),cv2.IMREAD_COLOR)
                if bgr is None or (bgr.shape[1],bgr.shape[0])!=pixels:
                    raise ValueError("Unexpected capture dimensions")
                return self.runner.run(bgr,stamp,(perf_counter()-started)*1000)
            finally:
                pool.drain()

        def tick(self):
            if self.closed: return
            try:
                self._tick()
            except Exception as exc:
                self.fail(f"Live debugger stopped: {type(exc).__name__}. Check display/permissions and restart.")

        def _tick(self):
            while True:
                try: kind,payload=self.events.get_nowait()
                except Empty: break
                if kind=="key": self.command(payload)
                elif kind=="content" and self.pending=="content":
                    self.pending=None; self.configure_capture(*payload)
                elif kind=="image" and self.pending=="image":
                    self.pending=None; image,error,stamp=payload
                    if error is not None or image is None:
                        self.fail("Screen capture failed. Check permission and restart.")
                    elif self.filter is not None and not self.paused:
                        self.future=self.executor.submit(self.process_image,image,stamp,self.capture_start)
                if self.closed: return
            current=next((s for s in A.NSScreen.screens() if display_id(s)==did),None)
            if current is None or signature(current)!=initial_sig:
                if not self.fatal:
                    self.fail("Display geometry changed. Restart the debugger.")
                self.window.orderOut_(None)
                return
            if self.pending and perf_counter()-self.pending_since>15:
                self.pending=None; self.fail("Capture callback timed out. Restart.")
            if self.future is not None and self.future.done():
                future,self.future=self.future,None
                try:
                    value=future.result()
                    if self.initializing: self.runner=value; self.initializing=False
                    elif self.filter is not None:
                        now=perf_counter(); self.period=now-self.last_publish if self.last_publish else None
                        self.last_publish=now; self.result=value; self.error=value.error; self.prepare_mask(); self.canvas.setNeedsDisplay_(True)
                except Exception as exc:
                    self.initializing=False
                    self.fail(f"Initialization or processing failed: {type(exc).__name__}. Check local OCR configuration.")
            if self.filter is not None and self.runner is not None and not self.paused and not self.pending and self.future is None and perf_counter()>=self.next_capture:
                self.pending="image"; self.capture_start=self.pending_since=perf_counter()
                self.next_capture=self.capture_start+interval/1000
                SC.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
                    self.filter,self.capture_cfg,lambda image,error:self.events.put(("image",(image,error,perf_counter()))))
            if not self.hidden and perf_counter()-self.last_redraw>=0.25:
                self.last_redraw=perf_counter(); self.canvas.setNeedsDisplay_(True)

        def prepare_mask(self):
            self.mask_image=None
            if self.stage!=3 or self.result is None: return
            mask=self.result.stages.get(3,{}).get("text_mask" if self.view else "border_img")
            if mask is None: return
            ok,encoded=cv2.imencode(".png",mask_bgra(mask,bool(self.view)))
            if ok:
                raw=encoded.tobytes(); data=NSData.dataWithBytes_length_(raw,len(raw))
                self.mask_image=A.NSImage.alloc().initWithData_(data)

        def paint(self,view):
            r=self.result; data=r.stages.get(self.stage,{}) if r else {}
            font=A.NSFont.monospacedSystemFontOfSize_weight_(10,A.NSFontWeightMedium)
            def text(s,x,y,c="#ffffff"):
                NSAttributedString.alloc().initWithString_attributes_(str(s),{A.NSFontAttributeName:font,A.NSForegroundColorAttributeName:color(c)}).drawAtPoint_((x,y))
            def rect_for(item):
                try: return pixel_rect(item["bbox"],(r.width,r.height),points)
                except (KeyError,TypeError,ValueError): return None
            def box(item,c,caption):
                b=rect_for(item)
                if b is None: return
                x,y,w,h=b; color(c).setStroke(); path=A.NSBezierPath.bezierPathWithRect_(A.NSMakeRect(x,y,w,h)); path.setLineWidth_(1.5); path.stroke()
                text(caption,x,max(0,y-13),c)
            if self.stage==2 and data:
                for i,item in enumerate(data.get("raw_items" if self.view else "phrase_items",[])):
                    suffix=" "+" ".join(str(item.get("text") or "").split())[:60] if self.show_text else ""
                    box(item,"#66ff66" if self.view else "#2beaff",f"{'R' if self.view else 'P'}{i}"+suffix)
            elif self.stage==3 and self.mask_image is not None:
                self.mask_image.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(A.NSMakeRect(0,0,*points),A.NSMakeRect(0,0,0,0),A.NSCompositingOperationSourceOver,1.0,True,None)
            elif self.stage in (4,5) and data:
                candidate=self.stage==4 and self.view
                items=data.get("candidates" if candidate else "elements",[])
                for item in items:
                    typ=item.get("type","unknown"); ident=item.get("candidate_id" if candidate else "element_id","?")
                    suffix=f" [{item.get('state','unknown')}]" if self.stage==5 else ""
                    box(item,COLORS.get(typ,"#ffe66a"),f"{ident} {typ}{suffix}")
                if self.stage==5 and self.view:
                    by_id={e.get("element_id"):e for e in items}
                    color("#ffb43b").setStroke()
                    for e in items:
                        parent=by_id.get(e.get("parent_id")); b=rect_for(e); p=rect_for(parent) if parent else None
                        if b and p:
                            path=A.NSBezierPath.bezierPath(); path.moveToPoint_((p[0]+p[2]/2,p[1]+p[3]/2)); path.lineToPoint_((b[0]+b[2]/2,b[1]+b[3]/2)); path.stroke()
            lines=[f"LIVE DEBUG  S{self.stage} {VIEWS[self.stage][self.view]}",
                   f"{'PAUSED' if self.paused else 'STARTING' if self.initializing else 'PROCESSING' if self.future or self.pending else 'LIVE'} | {pixels[0]} x {pixels[1]} px"]
            if self.runner: lines.append(f"{self.runner.engine} | S0 {self.runner.init_ms:.1f} ms (once)")
            if r:
                lines += [f"Frame {r.frame_id} | age {perf_counter()-r.captured_at:.2f} s",f"Capture+convert {r.capture_ms:.1f} ms",f"Pipeline {r.processing_ms:.1f} ms"]
                for i,name in enumerate(("Theme","OCR","Preprocess","Classify","States"),1):
                    t=r.timings_ms.get(i); lines.append(f"S{i} {name:11} {'not run' if t is None else f'{t:.1f} ms'}"+(' FAILED' if t is not None and i not in r.stages else ''))
                lines.append(f"Paint {self.draw_ms:.1f} ms"+(f" | {1/self.period:.2f} frames/s" if self.period else ""))
                if self.stage==1 and data: lines.append(f"{data['detected_theme']} | median {data['median_luma']}")
                elif self.stage==2 and data: lines.append(f"Raw {len(data['raw_items'])} | phrases {len(data['phrase_items'])} | height {data['text_height']} px")
                elif self.stage==3 and self.view and data and data.get('text_mask') is None: lines.append("Text mask disabled")
                elif self.stage==4 and data: lines.append(f"Candidates {len(data['candidates'])} | elements {len(data['elements'])}")
                elif self.stage==5 and data: lines.append(f"Elements {len(data['elements'])}")
            if self.error: lines += [self.error[i:i+48] for i in range(0,len(self.error),48)]
            lines += ["UI Debug menu | Ctrl+Option+0–5", "P pause / H hide / T text / Q quit"]
            width=min(points[0]-12,max(280,max(map(len,lines))*6.2+16)); x=max(6,points[0]-width-6)
            color("#202933").setFill(); A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(A.NSMakeRect(x,26,width,len(lines)*14+12),5,5).fill()
            for i,line in enumerate(lines): text(line,x+7,32+i*14,"#79edb7" if i==0 else "#ffffff")

        def close(self):
            if self.closed: return
            self.closed=True; self.timer.invalidate()
            for monitor in self.monitors: A.NSEvent.removeMonitor_(monitor)
            self.window.orderOut_(None); self.window.close()
            A.NSStatusBar.systemStatusBar().removeStatusItem_(self.status)
            app.stop_(None)
            # Wake the AppKit event loop after stop_ (which may run from a timer).
            wake=A.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                A.NSEventTypeApplicationDefined,(0,0),0,0,0,None,0,0,0)
            app.postEvent_atStart_(wake,True)

    controller=Controller()
    previous=signal.signal(signal.SIGINT,lambda *_:controller.events.put(("key","Q")))
    try: app.run()
    finally:
        controller.close()
        controller.executor.shutdown(wait=True,cancel_futures=True)
        signal.signal(signal.SIGINT,previous)


def main():
    live_dir = Path(__file__).resolve().parent
    project_dir = live_dir.parent
    sys.path.insert(0, str(live_dir))
    sys.path.insert(0, str(project_dir))
    p=ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=project_dir / "config.json")
    p.add_argument("--engine",choices=("rapidocr","tesseract"))
    p.add_argument("--monitor",type=int,default=0)
    p.add_argument("--list-monitors",action="store_true")
    p.add_argument("--stage",type=int,choices=range(6),default=5)
    p.add_argument("--interval-ms",type=int)
    p.add_argument("--plain-keys",action="store_true",help="Observe bare 0–5; digits still reach the active app")
    p.add_argument("--no-hotkeys",action="store_true",help="Menu controls only; no keyboard monitoring")
    p.add_argument("--image",type=Path,help="Headless pipeline smoke test")
    args=p.parse_args()
    if args.list_monitors:
        run_macos(args,{},250); return
    from pipeline_runner import load_config
    cfg=load_config(args.config,args.engine)
    interval=args.interval_ms if args.interval_ms is not None else cfg.get("live",{}).get("capture_interval_ms",250)
    if isinstance(interval,bool) or not isinstance(interval,int) or interval<50: p.error("Interval must be an integer >=50 ms")
    if args.image: smoke(args,cfg)
    else: run_macos(args,cfg,interval)

if __name__=="__main__": main()
