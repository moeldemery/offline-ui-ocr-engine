# Project Context: Offline UI Element Detection Pipeline (S0–S5+)

> **Version note:** The pipeline has been **substantially restructured** since the previous summary. Stage numbers have been shifted, a new S0 (initialization) was added, S2 was heavily upgraded, S3 now does dual-polarity processing, S4 was modularized, and S5 grew a full state-inference + hierarchy engine. This document reflects the current architecture.

---

## 1. Mission

Build a **fully offline, deterministic, self-calibrating CV pipeline** that ingests a Citrix-rendered screenshot (pixels only, no UIA/DOM) and produces a **structured, hierarchical representation of every UI element** — inputs, dropdowns, dates, checkboxes, radios, tabs, buttons, labels, panels — with:

- Type, bounding box (pixels + normalized)
- Label / anchor text
- Current value + state (filled/empty/checked/indeterminate/selected/active/disabled)
- Confidence status for each inferred value (`value_status`)
- Hierarchical parent-child relationships

The output feeds a downstream **action engine (S6+)** that will click/type/select in the live session without accessibility APIs.

## 2. Hard Constraints

| Constraint | Value |
|---|---|
| Runtime | Windows, old PCs, **CPU-only** |
| RAM budget | ≤ 1 GB |
| Latency budget | ~1–2 s per screenshot acceptable |
| Connectivity | **Zero internet on target machine** (models pre-shipped) |
| Training data | **None** — no labeling, no fine-tuning |
| Automation | Fully automated, no human-in-the-loop |
| App variability | **Different apps** — must generalize |
| DPI / scaling | Varies per machine |
| Themes | Light + dark, layouts identical, colors invert |
| Capture | Citrix Thinwire (potential compression blur) |

## 3. Core Design Philosophy

Three principles drive every decision:

1. **`text_height` (from S2) is the anchor.** All geometric thresholds are expressed as multiples of median OCR text height — e.g., input height ≈ 1.5–2.2× text_height, checkbox side ≈ 0.9–1.3× text_height, label gap ≤ 3× text_height. This single dependency makes the pipeline DPI/resolution-independent.

2. **Everything is relative.** Theme is detected per-screenshot (S1); color decisions use relative differences ("interior differs from surround by ≥ Δ"). Border masks are computed via **dual-polarity** (S3) so no absolute color assumption is made. Relationships in the graph are topological (LEFT_ANCHOR, PARENT_SECTION), never coordinate-based.

3. **Every stage is inspectable, and every stage is config-driven.** Each stage emits a JSON artifact + debug PNG. All thresholds live in `config.json`. When something misclassifies, you can see exactly which stage and which parameter caused it. There is no labeled dataset — debug artifacts are the ground truth.

**New in this version:** the pipeline is now a proper **modular package** under `src/` with **explicit initialization (S0)** that runs once per process, **benchmark scripts** for both OCR engines, and **formalized state inference (S5)** with config-driven thresholds.

## 4. Project Structure

```
project/
├── config.json                     # All thresholds, runtime, model paths
├── snapshot1.png                   # Reference screenshot
├── src/
│   ├── s0_initialization.py        # Runtime setup, OCR engine init
│   ├── s1_detect_theme.py          # Light/dark detection
│   ├── s2_ocr_text_height.py       # OCR + text-height calibration + phrase grouping
│   ├── s3_pre_process.py           # Border edges + text mask (dual-polarity)
│   ├── s4_geometry_and_classify.py # Entry point for S4
│   ├── s4_modules/
│   │   ├── s4_classify.py          # Main classification logic
│   │   ├── s4_visualize.py         # Overlay renderer
│   │   └── (config, geometry, ocr helpers — modularized)
│   ├── s5_ui_state.py              # State inference + hierarchy
│   └── benchmark_rapidocr.py
│   └── benchmark_tesseract.py
└── debug/                          # All per-stage JSON + PNG artifacts
```

## 5. Stage-by-Stage Architecture

### S0 — Initialization & Runtime Configuration
**File:** `s0_initialization.py`
**Input:** `config.json`
**Output:** In-memory singleton `_RUNTIME` (not JSON), plus `init_report` for diagnostics.

Runs **once per process** before any OCR-dependent stage.

Responsibilities:
- **Validate runtime config** — rejects boolean where integer expected, out-of-range, invalid engine names, etc.
- **Resolve model paths** relative to config dir; **verify files exist** (RapidOCR det/rec/cls/rec_dict, Tesseract `tesseract` binary + `*.traineddata` files). This enforces offline operation.
- **Set ONNX Runtime env vars** *before* importing RapidOCR: `OMP_NUM_THREADS`, `OMP_WAIT_POLICY=PASSIVE`, `ORT_THREAD_POOL_SIZE`. Also `RAPIDOCR_OFFLINE=1` to prevent auto-downloads.
- **Instantiate OCR engine**:
  - **RapidOCR:** `RapidOCR(params={"Global.use_cls": ..., "Rec.rec_batch_num": ..., "EngineConfig.onnxruntime.intra_op_num_threads": ..., "inter_op_num_threads": ...})`
  - **Tesseract:** lazy via `pytesseract`
- **Configure OpenCV** *after* OCR init (because RapidOCR imports ONNX Runtime which can flip OpenCV defaults): `cv2.setNumThreads()`, `cv2.ocl.setUseOpenCL()`, `cv2.setUseOptimized()`.
- **Optional warmup** (RapidOCR only): renders synthetic text into a dummy image, runs inference, verifies non-empty output. Off by default; config toggles it.
- **Capture `init_report`**: OpenCV version + thread settings, engine + ONNX providers (via `ocr_engine.text_det.session.session.get_providers()`), Python/NumPy/ONNX/rapidocr versions, init time.

**Accessors (module-level functions used by S2, S4, benchmarks):**
- `initialize_system(config, engine_name=None, config_dir=None) -> dict`
- `get_runtime() -> dict` — raises if not initialized
- `get_ocr_engine()` — the live RapidOCR instance
- `get_engine_name()` — `"rapidocr"` or `"tesseract"`
- `get_runtime_config()` — snapshot without live objects

**Conflict handling:** if `initialize_system` is called twice with different engines, raises `ValueError`. Same-engine calls return the existing singleton.

### S1 — Theme Detection 
**File:** `s1_detect_theme.py`
**Function:** `detect_theme_from_image(img, threshold=115, max_sample_width=320, ambiguity_margin=15)`
**Output:** JSON — `{detected_theme, median_luma, mean_luma, threshold, ambiguity_margin, theme_margin, theme_ambiguous, dark_pixel_ratio, light_pixel_ratio, width, height, sample_width, sample_height}`

Downsamples to 320 px wide, converts to grayscale thumbnail, computes median/mean luma and histogram split. `theme_margin` and `theme_ambiguous` provide a **confidence signal** — if margin is within the ambiguity band, downstream stages should be more conservative.

**Downstream dependency:** `detected_theme` feeds S2 (invert for Tesseract on dark) and S4/S5 (theme-relative luma comparisons).

### S2 — OCR & Text-Height Calibration 
**File:** `s2_ocr_text_height.py`
**Function:** `run_ocr_stage(bgr_img, engine, lang, min_confidence, fallback_text_height, theme_hint, preprocess_invert, save_debug_image, debug_image_path, ocr_engine_instance, adaptive_resolution, max_long_side, min_scaling_factor, preserve_original_resolution)`
**Output:** Rich JSON (see below).

**Supports both engines** via unified interface. Requires `ocr_engine_instance` for RapidOCR unless S0 has been initialized.

**Key features:**

- **Adaptive resolution (new):** if image's long side exceeds `max_long_side` (default 1600 px), downscale by `max_long_side/long_side`, run OCR, then **scale all bboxes and polygons back to original coordinates**. This cuts OCR time 3–5× on 4K screenshots with no accuracy loss. Records `ocr_input_width/height`, `adaptive_resolution_applied`, `scale_factors`.

- **Multi-strategy text-height calibration (`resolve_text_height`):**
  1. **OCR median height** — preferred. Requires ≥ 3 samples AND passes `_has_good_dispersion` (IQR/max_height < 0.5). Emits `calibration_reliable: true`.
  2. **Visual text height** (`_estimate_visual_text_height`) — for each OCR bbox, binarizes with Otsu, computes row-projection transitions to find glyph row runs, takes median of per-region glyph heights. Cross-checks OCR median.
  3. **Morphological mask fallback** — connected-components heights from a fresh Otsu mask. Requires ≥ 2 plausible components.
  4. **External text mask** — from caller.
  5. **Fixed fallback** (default 14 px).

- **Phrase grouping** (`_group_observations_into_phrases`): clusters observations into rows by vertical center, then merges within-row adjacent items when the gap ≤ `0.5 × avg_height`. **Conservative** — only adjacent merges, no progressive accumulation. Preserves `source_ids` (list) and `polygons` (list of original polygons) for provenance.

- **Output fields:**
```
{
  engine, lang, preprocess_strategy, theme_hint,
  elapsed_seconds, timings: {preprocess_ms, ocr_inference_ms, init_and_normalize_ms,
                              calibration_ms, grouping_ms, labeling_ms, debug_viz_ms, total_ms},
  text_height, text_height_source, ocr_median_height,
  ocr_calibration_samples, visual_text_height, calibration_reliable,
  full_text, observation_count, word_count, phrase_count,
  raw_items: [{source_id, text, confidence, bbox, polygon, box}],
  phrase_items: [{text, confidence, bbox, polygon, source_ids, polygons}],
  initial_labels: [{type, source, bbox, ocr_bbox, text, label, confidence, source_ids}],
  image_width, image_height, ocr_input_width, ocr_input_height,
  adaptive_resolution_applied, scale_factors, preserve_original_resolution
}
```

**Engine-specific behavior:**
- **Tesseract:** BGR→RGB; `preprocess_invert=True` needed for dark theme (inverted contrast bug). Confidence is 0–100 → scaled to 0–1.
- **RapidOCR:** BGR passthrough (native). Handles inverted contrast. Merges same-line text into phrases (this is the main complication for S4).

### S3 — Preprocessing: Border Edges & Text Mask *(was old S1, upgraded)*
**File:** `s3_pre_process.py`
**Functions:** `build_border_map_from_array(bgr_img, scale, theme_hint, canny_low, canny_high, blackhat_thresh, generate_text_mask, save_debug_images, debug_prefix)` and `build_border_map_from_path(...)`
**Output:** `{border_img: uint8 mask, text_mask: uint8 or None, width, height, requested_scale, effective_scale, effective_kernels, border_pixels, masked_text_pixels, elapsed_ms, theme_hint, canny_low, canny_high, blackhat_thresh, generate_text_mask}` + saved PNGs.

**Critical change — dual-polarity processing (new):**

Runs the whole extraction pipeline **twice** — once on grayscale, once on its inverse — and ORs the results. This removes the dependency on theme hint (though it's still accepted for diagnostics). Guarantees both light borders (on dark bg) and dark borders (on light bg) are captured.

Per polarity (`extract_borders_and_text_mask_single_polarity`):
- **Border mask:** Gaussian blur → Canny (low=50, high=140).
- **Text mask:** `MORPH_BLACKHAT` with char kernel (odd, ~9×scale) → threshold → morph-open with 2×2 to remove AA specks → light vertical dilation (1×4×scale) → **erode 2×2 guard** to avoid eating nearby borders → subtract from border_edges so text and border don't overlap.

**Final:**
- `border_img = edges_pos OR edges_inv` — contains **both widget structure AND text glyphs** (important: text is *not* removed from border_img in this design).
- `text_mask = (mask_pos OR mask_inv) AND NOT border_img` — pure text evidence, disjoint from border.

**Morphology scale (`scale`)** is distinct from the geometry scale in S4. Clamped to [0.5, 10]; kernel sizes are bounded (char_k ≤ 51, vert_h ≤ 31) to prevent memory blowup on high-DPI screenshots.

**Atomic PNG writes** — writes to temp file then renames, so concurrent runs can't leave partial artifacts. Stale `text_mask` PNG is unlinked if generation is disabled.

### S4 — Geometry Detection & Element Classification *(was old S3, modularized)*
**Entry:** `s4_geometry_and_classify.py`
**Modules:** `s4_modules/s4_classify.py` (`run_geometry_and_classify`), `s4_modules/s4_visualize.py` (`save_classified_visualization`), plus config/geometry/ocr helpers from the previous modularization pass.
**Input:** S1 theme JSON, S2 OCR JSON, S3 border PNG + JSON.
**Output:** JSON with `{width, height, text_height, detected_theme, candidate_count, count, candidates, elements, ocr_engine, ocr_observation_count, ocr_phrase_count, ocr_initial_label_count, visual_text_height, ocr_calibration_samples, calibration_reliable}` + debug PNGs (`_candidates.png`, `_classified.png`).

**Entry-point validations (new):**
- S2 data must be from the **same OCR engine** as the current S0 runtime.
- S2 `image_width/height` must match the loaded screenshot dimensions.
- Raises clear `SystemExit` if any check fails.

**Internal flow (unchanged in logic, refined in edges):**

- **3a. Contour extraction (`detect_geometry_candidates`):** `RETR_TREE`, verify near-axis-aligned rectangle (angle ≤ 3°, rectangularity ≥ 0.78, perimeter ≥ 80% of ideal), dedupe nested rings, verify **stroke uniformity** via distance-transform CV ≤ 0.80 and half-thickness ≤ 6 px. Coarse types: `small_box`, `single_row_box`, `tall_box`, `panel`, `container`.

- **3b. OCR association:** slice `raw_items` per leaf geometry box using horizontal overlap (min_overlap=0.10) with vertical alignment. Two split helpers handle merged phrases:
  - `_split_straddling_ocr_item` — splits "Attending physician Dr. med. J. Beispiel" at box left border.
  - `_split_text_for_buttons` — distributes words across multiple button boxes by character-proportional x-range overlap (>40%).

- **3c. Classification:** checkbox/icon-button disambiguation (short-symbol or BUTTON_HINT → button; long text from straddle → checkbox with that label; empty + right-label → checkbox; empty + no label → icon button). Tab strips. Tall boxes → `text_input`. General single-row → `_classify_button_vs_input` with weighted features (left-label, text alignment, interior fill vs surround, aspect). Right-chevron detection → `dropdown`; date-label/value regex → `date_input`.

- **3d. Pass 3 (containers):** `panel` or `group_box` (if title label present at top-left). **Known limitation:** S3's stroke-uniformity filter drops faint large section borders, so `group_box` is unreliable — this is intentional; S5 compensates via containment.

- **3e. Pass 4 (leftover labels):** unconsumed phrases emitted as `type: "label"` — these become section headers ("patient", "Stay", "Discharge") and floating text.

**Key gotchas preserved:**
- Pass `raw_items` (not `phrase_items`) — geometry slicing needs word-level granularity.
- Straddle-split consumes the phrase; reconstruct `straddled_prefix + " " + inside_text` for checkbox labels.
- +/- toolbar buttons → icon-button fallback.

### S5 — UI State Inference & Hierarchy *(was old S4, vastly expanded)*
**File:** `s5_ui_state.py`
**Function:** `infer_ui_states(bgr_or_gray_img, elements, detected_theme, toggle_ink_threshold, config)`
**Output:** `{width, height, detected_theme, count, state_summary, elements, hierarchy: {parent_id, children_ids, root_ids}}`

Each input element (from S4) is **deep-copied and validated** (bbox in-bounds, type is string, `ocr_bbox` independent), then enriched with state.

**Validation gates (new):**
- `_validate_elements` rejects duplicate `element_id`, out-of-frame bbox, non-positive dimensions.
- `_validate_theme` requires `"light"` or `"dark"`.
- `_validate_thresholds` requires `[0,1]`.
- `_validate_config` reads from `config["ui_state"]` (falls back to legacy `config["s5_state"]`), rejects booleans where numerics expected.

**Rich state model (new):**

| Element | States | Method |
|---|---|---|
| **checkbox** | `checked` / `unchecked` / `indeterminate` / `unknown` | Interior ink ratio + connected-component analysis. Mark detected centrally; **aspect ratio > 2.0** → indeterminate (horizontal line). |
| **radio** | `selected` / `unselected` / `unknown` | Central dot via CC centroids in `[radio_dot_min_size, radio_dot_max_size]` range. |
| **text_input / date_input** | `filled` / `empty` / `placeholder` / `unknown` | OCR text → placeholder regex → visual ink-ratio fallback. |
| **dropdown** | `selected` / `unselected` / `unknown` | OCR text preferred; visual check on left 85% (excludes right 15% chevron zone). Short values in wide boxes treated as selected. |
| **tab** | `active` / `inactive` / `unknown` | Top-border continuity + ink ratio vs left/right siblings (1.3× ratio). Single-tab rows → `unknown` (insufficient evidence). |
| **button** | `enabled` / `disabled` / `unknown` | Interior ink ratio vs median of neighboring buttons on same row. |
| **label** | `display` / `empty` | Text presence. |
| **group_box / panel** | `container` | — |

**Every element now carries `value_status`:**
- `"verified"` — OCR-confirmed
- `"visual"` — inferred from pixel evidence only
- `"short_value"` — small value in wide box (dropdown heuristic)
- `"unreadable"` — OCR text present but low quality
- `"unknown"` — no evidence either way

**Hierarchy builder (`_build_hierarchy`):**
- **Containment-based** (replaces the previous Y-based header grouping).
- Container candidates = `group_box` + `panel`.
- Each non-container finds the **smallest containing container** whose area ≥ 1.2× the element's.
- **Cycle detection** via DFS with back-edge removal.
- **Reciprocal relationship fixing** — any parent/child mismatch is corrected.
- Output: `parent_id` (dict id → parent id), `children_ids` (dict id → [child ids]), `root_ids` (list).

**Second pass** (after initial state assignment): tabs grouped into rows for active-state inference; buttons compared to siblings for enabled/disabled.

**State inference is fully config-driven** via `config["ui_state"]`:
- `ink_threshold`, `indeterminate_threshold`
- `min_inset_px`, `inset_ratio`
- `radio_dot_min_size`, `radio_dot_max_size`
- `tab_horizontal_gap_factor`, `tab_vertical_tol_factor`
- `enabled_contrast_factor`
- `hierarchy_overlap_threshold`
- `enable_speculative_sections`

### S6+ — Graph Builder & Action Engine *(not in provided files)*
The previous S5 (spatial graph with anchors, neighbors, `max_neighbors`/`max_distance`) becomes **S6**, and the action engine becomes **S7+**. Everything from the previous summary about graph construction (pure Euclidean distance neighbors, uniform `nearest_neighbor_N` keys, anchor recovery from S2 for consumed labels, double-line anchor rendering) carries forward — it just slots after S5 instead of S4.

## 6. Data Contracts

| From → To | Key fields |
|---|---|
| S0 → all | In-memory singleton: `ocr_engine`, `engine_name`, `init_report`, `runtime_config` |
| S1 → S2, S4, S5 | `detected_theme`, `theme_ambiguous` |
| S2 → S4 | **`raw_items` (required)**, `phrase_items`, `initial_labels`, `text_height`, `calibration_reliable`, `visual_text_height` |
| S2 → S4 (validation) | `image_width`, `image_height` (must match screenshot), `engine` (must match S0) |
| S3 → S4 | `border_img` (mask), `text_mask` (mask) |
| S4 → S5 | `elements` (flat list with `type, bbox, text, label, confidence, source`) |
| S5 → S6 | `elements` (enriched: `state, value, value_status, checked, enabled, selected, active, state_metrics, state_evidence`), `hierarchy` |

## 7. Key Heuristics to Preserve (for a new agent)

1. **`text_height` is the anchor.** Never hardcode pixel thresholds — always multiply by `text_height` (or `scale = text_height / 14`).
2. **`calibration_reliable` is a signal.** If false, downstream should be more conservative.
3. **Adaptive resolution in S2** — never disable without a benchmark; it's a 3–5× speedup on large screenshots.
4. **Pass `raw_items` to S4.** `phrase_items` are merged; geometry slicing needs word-level granularity.
5. **Dual-polarity in S3.** Don't regress to single-polarity — it broke on dark themes.
6. **Small morphology kernels.** Heavy dilation/closing fuses adjacent widgets (fixed bug).
7. **Straddle-splitting and proportional text-slicing** are what make merged OCR usable. Do not revert.
8. **Checkbox vs icon-button:** short-symbol or BUTTON_HINT match → button; long text → checkbox label; no text + right label → checkbox; no text + no label → icon button. Never assume small square = checkbox.
9. **Container-based hierarchy (S5), not Y-based.** Containment with area ≥ 1.2× and smallest-wins is the rule.
10. **Cycle detection is mandatory** in hierarchy — reciprocal relationships must be validated.
11. **`value_status`** distinguishes verified vs visual vs unreadable — downstream action logic should weight these differently.
12. **Config-driven everywhere.** No magic numbers in code — pull from `config.json`.
13. **Atomic PNG writes.** Never leave a half-written debug artifact — future runs may misinterpret it.
14. **S0 must be called before any OCR stage.** Singleton with engine-conflict detection.

## 8. Benchmark Infrastructure

Two scripts (`benchmark_rapidocr.py`, `benchmark_tesseract.py`):

- **RapidOCR:** cold init → first inference → 5 warm runs → 10 measurement runs with `gc.collect()` → per-stage averages → memory via `psutil` → JSON with full environment (Python, NumPy, OpenCV, ONNX, rapidocr versions) and `init_report`.
- **Tesseract:** simpler — first run + 3 warm runs.

Outputs go to `debug/benchmark_<engine>_<stem>.{json,png}`. **Use these to measure impact of any change** — especially if considering engine swaps.

## 9. Known Limitations & Open Questions

**S0:**
- Warmup is optional and off by default (config toggle). Enabling it eliminates first-inference jitter.
- Thread configuration (intra/inter op) must match deployment hardware — currently 1 intra, 1 inter for CPU-only constraint.

**S1:**
- Ambiguity band is a hint only — currently ignored by downstream stages (open question: should it gate confidence?).

**S2:**
- Adaptive resolution assumes proportional downscaling — no separate x/y scaling (fine for uniform DPI changes).
- Visual text height can be noisy on heavily compressed screenshots.
- `calibration_reliable=false` cases still emit a text_height — downstream doesn't currently branch on it (open question: should it?).

**S3:**
- Thinwire blur can break contour continuity in extreme cases.
- Text mask is only used by S4 for disambiguation; not consumed by any OCR-side pre-mask (potential future optimization).

**S4:**
- **`group_box` detection is unreliable** — S3's stroke-uniformity filter drops faint large borders. S5 compensates via containment but this means hierarchy granularity depends on tab-strip / panel detection quality.
- No radio support yet (S5 supports the state model, but S4 doesn't emit `radio` type — would need circularity check).
- Buttons with rounded corners may fail `min_rectangularity=0.78`.
- Tab detection requires ≥ 2 siblings.

**S5:**
- **Checkbox indeterminate detection via aspect ratio > 2.0** — fragile for exotic dash styles.
- Button enabled detection compares to sibling median — isolated buttons return `unknown`.
- Placeholder regex (`^[\s_\-./:]+$`) may miss language-specific placeholders (e.g., German "leer").
- Speculative sections are config-gated (`enable_speculative_sections`) but currently unimplemented in the file we have — verify with the user.

**Cross-cutting:**
- **No regression dataset.** Everything is validated against `snapshot1.png` and whatever else the user has. **This is the biggest risk** — every heuristic fix can silently regress another scenario.
- **Only one screenshot has been validated end-to-end.**

## 10. What the Next Agent Should Request

Before writing any code:

1. **The full `src/` tree** including:
   - `s4_modules/` files (`s4_classify.py`, `s4_visualize.py`, and any config/geometry/ocr helpers)
   - **The tail of `s5_ui_state.py`** — the file provided ends mid-function (after "Infer button enabled state" `for idx, el in enumerate(updated):`). You need the rest.
   - Any `__init__.py` files
2. **`config.json`** in full — every stage reads from it.
3. **The current `debug/` folder** — S0 (none), S1–S5 JSONs + PNGs for `snapshot1.png`. These are the only ground truth.
4. **The main orchestrator** — the script that calls S0→S5 in sequence (not provided in these files but is clearly running somewhere).
5. **A wish list of 20–50 additional real screenshots** across:
   - Light + dark
   - 100%/125%/150% DPI
   - Different apps
   - At least one Citrix-compressed frame
6. **S6/S7 definitions** — what actions must eventually be automated.
7. **Benchmark results** on the target hardware for both engines — determines whether latency optimization is needed.
8. **Whether the user wants to fix `group_box` detection (S3/S4)** or **generalize S5's hierarchy fallback** first — both would remove the biggest quality gap.

## 11. Non-Obvious Context to Carry Forward

- **The user is not chasing perfection — they want a working, generalizable detector under hard constraints.** Every design decision leans toward deterministic + inspectable over statistically accurate. **Do not propose ML.**
- **The user values modularity.** S3→S4 was split into `s4_modules/`; keep future stages similarly split when they exceed ~500 lines.
- **The user iterates visually.** Every change is validated against overlay PNGs and JSON artifacts. Always emit debug artifacts.
- **The user has caught several subtle bugs by reading JSON carefully** — missing labels, merged-text slicing failures, `max_neighbors=100` yielding only 8, isolated section headers, checkbox/icon-button confusion. They reason geometrically and expect you to defend changes with geometric reasoning.
- **Stage boundaries are load-bearing.** S3 is pure preprocessing. S4 is pure classification. S5 is pure state + hierarchy. Do not bleed responsibilities.
- **Initialization (S0) exists now.** Any script that imports an OCR-dependent stage must call `initialize_system(config)` first, or pass a pre-initialized engine explicitly.
- **All numeric parameters live in `config.json`.** Adding a hardcoded constant in a stage is a code smell — add it to config with a sane default and a validation gate.

---

