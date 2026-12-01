# Offline UI Element Detection Pipeline

> **Pixel-only. CPU-only. Zero internet. Zero labeled data.**
> Detect, classify, infer state, **and build the relationship graph** of every UI element in a Citrix-rendered screenshot — with a fully deterministic, self-calibrating CV pipeline that emits a **clean, automation-ready JSON schema**.

<p align="center">
  <img alt="Offline" src="https://img.shields.io/badge/connectivity-100%25%20offline-critical?style=for-the-badge&logo=wifi&logoColor=white"/>
  <img alt="CPU" src="https://img.shields.io/badge/runtime-CPU--only-blue?style=for-the-badge&logo=intel&logoColor=white"/>
  <img alt="RAM" src="https://img.shields.io/badge/RAM-%E2%89%A4%201%20GB-informational?style=for-the-badge"/>
  <img alt="Latency" src="https://img.shields.io/badge/latency-1--2s%20%2F%20shot-success?style=for-the-badge"/>
  <img alt="ML" src="https://img.shields.io/badge/ML-none%20%C2%B7%20no%20training%20data-9cf?style=for-the-badge"/>
  <img alt="Deterministic" src="https://img.shields.io/badge/output-deterministic-orange?style=for-the-badge"/>
</p>

---

## 🎯 Mission

Given **nothing but pixels** — no UIA, no DOM, no accessibility tree — the pipeline reconstructs a **structured, hierarchical, action-ready view of a UI**:

- 🧩 **Every element**: inputs, dropdowns, dates, checkboxes, radios, tabs, buttons, labels, panels, containers
- 📐 **Every geometry**: pixel bbox + normalized `[nx, ny, nw, nh]` for resolution independence
- 🏷️ **Every label**: OCR-anchored text with word-level provenance
- 🔘 **Every state**: filled/empty, checked/unchecked/indeterminate, selected, active, enabled/disabled
- 🔗 **Every relationship**: anchor + parent section + nearest-neighbor graph
- 📦 **A stable JSON schema (`schema_version: "1.0"`)** that a downstream **action engine** can drive directly

---

## ✨ Why This Exists

| Constraint | Value |
|---|---|
| 🖥️ Runtime | Windows, old PCs, **CPU-only** |
| 💾 RAM budget | **≤ 1 GB** |
| ⏱️ Latency | **~1–2 s** per screenshot |
| 🌐 Network | **Zero** on target machine (models pre-shipped) |
| 🏋️ Training data | **None** — no labels, no fine-tuning |
| 🤖 Automation | Fully automated, no human-in-the-loop |
| 🎨 Variability | Different apps · DPI · light + dark themes |
| 📡 Capture | Citrix Thinwire (compression blur tolerated) |

**No ML.** Deterministic, inspectable, config-driven CV — on purpose.

---

## 🧠 Design Philosophy

> Three principles drive **every** decision.

### 1️⃣ `text_height` is the anchor
All geometric thresholds are expressed as **multiples of median OCR text height** — not pixels.
Input height ≈ `1.5–2.2 × text_height`, checkbox ≈ `0.9–1.3 ×`, label gap ≤ `3 ×`.
**One dependency → DPI/resolution independence.**

### 2️⃣ Everything is relative
- Theme detected **per screenshot** (S1)
- Borders extracted via **dual-polarity** (S3) — no absolute color assumptions
- Relationships are **topological** (`LEFT_ANCHOR`, `PARENT_SECTION`, `nearest_neighbor_N`) — never coordinate-based

### 3️⃣ Every stage is inspectable & config-driven
- Each stage emits a **JSON artifact** + **debug PNG**
- All thresholds live in `config.json`
- No regression dataset — **debug artifacts are the ground truth**

---

## 🏗️ Architecture at a Glance

```
┌──────────────────────────────────────────────────────────────────┐
│  snapshot.png  (pixels only)                                     │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S0  Initialization  ── runtime, OCR engine, ONNX env, singleton │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S1  Theme Detection  ── light / dark + ambiguity signal         │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S2  OCR + text_height calibration                               │
│       RapidOCR / Tesseract  ·  adaptive resolution  ·  phrases   │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S3  Pre-process  ── dual-polarity borders + text mask           │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S4  Geometry + Classification                                   │
│       contours → candidates → OCR association → element types    │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S5  State Inference + Containment Hierarchy                     │
│       value_status  ·  checked/active/disabled  ·  parent tree   │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S6  Relationship Graph  ── anchors · parent sections · k-NN     │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  S7  Action-Ready Output  ── schema 1.0 · bbox_norm · confidence│
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  Action Engine (downstream)  ── click / type / select            │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📦 Stage Breakdown

| Stage | File | Responsibility | Key Output |
|:---:|---|---|---|
| **S0** | `s0_initialization.py` | Runtime config, OCR singleton, ONNX/OpenCV env, warmup | `_RUNTIME` + `init_report` |
| **S1** | `s1_detect_theme.py` | Light/dark detection + ambiguity margin | `detected_theme`, `theme_ambiguous` |
| **S2** | `s2_ocr_text_height.py` | OCR, adaptive downscale, 5-tier text-height calibration, phrase grouping | `raw_items`, `phrase_items`, `text_height` |
| **S3** | `s3_pre_process.py` | **Dual-polarity** Canny borders + blackhat text mask | `border_img`, `text_mask` |
| **S4** | `s4_geometry_and_classify.py` + `s4_modules/` | Contour extraction → OCR association → type classification | `elements` (flat, typed) |
| **S5** | `s5_ui_state.py` | Per-type state inference + containment-based hierarchy | `elements` (enriched), `hierarchy` |
| **S6** | `s6_graph.py` | Anchor recovery · parent sections · Euclidean k-NN | `s6_graph.json` + vis |
| **S7** | `s7_output.py` | Schema 1.0 packaging · normalized bbox · confidence scoring | `s7_<stem>.json` + final vis |

Each stage writes a **JSON + PNG pair** into `debug/<stem>/`, grouped by input image.

---

## 🎛️ State Model (S5)

| Element | Possible States | Method |
|---|---|---|
| ☑️ **checkbox** | `checked` · `unchecked` · `indeterminate` · `unknown` | Interior ink ratio + CC analysis (aspect > 2.0 ⇒ indeterminate) |
| 🔘 **radio** | `selected` · `unselected` · `unknown` | Central dot via CC centroid size range |
| 📝 **text_input / date** | `filled` · `empty` · `placeholder` · `unknown` | OCR → placeholder regex → ink-ratio fallback |
| 🔽 **dropdown** | `selected` · `unselected` · `unknown` | OCR text or ink in left 85% (chevron excluded) |
| 📑 **tab** | `active` · `inactive` · `unknown` | Top-border continuity + sibling ink ratio |
| 🔲 **button** | `enabled` · `disabled` · `unknown` | Ink vs row-sibling median |
| 🏷️ **label** | `display` · `empty` | Text presence |

Every element carries **`value_status`** so downstream logic can weight evidence:

| Status | Meaning |
|---|---|
| `verified` | OCR-confirmed |
| `visual` | Inferred from pixels only |
| `short_value` | Small value, wide box (dropdown heuristic) |
| `unreadable` | OCR text present but low quality |
| `unknown` | No evidence |

---

## 🔗 S6 — Relationship Graph Builder

**File:** `s6_graph.py` → **`build_ui_graph(elements, s3_labels, max_neighbors=3, max_distance="max")`**

Consumes S4/S5 elements + S3 `initial_labels`, produces a fully-embedded adjacency graph where **every node knows its label, its section, and its k-nearest peers**.

### Node schema
```json
{
  "id": 12,
  "type": "text_input",
  "bbox": [x, y, w, h],
  "text": "",
  "label": "Geburtsdatum",
  "anchor": 3,               // id of the label node it points to
  "parent_section": 0,       // id of the section header
  "neighbors": {
    "nearest_neighbor_1": 5,
    "nearest_neighbor_2": 7,
    "nearest_neighbor_3": 9
  }
}
```

### 1. Anchor recovery
| Element type | Label position | Recovery strategy |
|---|---|---|
| `text_input` / `dropdown` / `date_input` | **LEFT** | Match `el.label` against S3 labels; clone into graph if missing |
| `checkbox` | **RIGHT** | Nearest label within **25 px vertical** and **≤ 250 px horizontal** to the right |

Missing labels are **auto-injected** as fresh `label` nodes — nothing is lost from the source OCR.

### 2. Parent sections
Header labels matched against a section keyword list (`"patient"`, `"Stay"`, `"Discharge"`); each non-label node is attached to the **closest header above it** within **350 px**.

### 3. Neighbors — pure Euclidean
For every node, all other nodes are ranked by **center-to-center Euclidean distance**; the top-`max_neighbors` are written under uniform keys `nearest_neighbor_1 … nearest_neighbor_N`. `max_distance` can cap the search radius (`"max"` = unlimited).

### 4. Visualization — `draw_graph()`
| Edge kind | Style |
|---|---|
| **Anchor** | **Double parallel line**, red if label is right, blue if left |
| **Parent section** | Yellow solid line |
| **Neighbor** | Grey solid line |
| **Nodes** | Type-colored rectangles with `id:type` captions |

Outputs: `debug/<stem>/s6_graph.json` + `debug/<stem>/s6_graph_vis.png`.

> ⚠️ **`max_neighbors=100` on a 30-element screen will still only emit 3 edges per node** — the parameter is per-node, not global. Old bug, already resolved.

---

## 📤 S7 — Action-Ready Output

**File:** `s7_output.py` → **`build_structured_ui_output(...)`** + **`save_final_visualization(...)`**

Fuses S5-enriched elements with the S6 graph into the **canonical schema** consumed by the action engine. **Containers are filtered out by default** (`include_containers=False`); only actionable leaves remain.

### Output schema — `schema_version: "1.0"`

```json
{
  "schema_version": "1.0",
  "screen": {
    "width": 2766,
    "height": 1656,
    "detected_theme": "light",
    "text_height": 18.4,
    "ocr_engine": "rapidocr"
  },
  "summary": {
    "element_count": 42,
    "by_type": { "text_input": 12, "dropdown": 3, "checkbox": 9, "button": 6, "label": 12 }
  },
  "elements": [
    {
      "id": "el_001",
      "section": "Patient",
      "type": "text_input",
      "label": "Name",
      "value": "Max Mustermann",
      "state": "filled",
      "checked": null,
      "bbox_pixel": [120, 340, 420, 36],
      "bbox_normalized": [0.0434, 0.2053, 0.1518, 0.0217],
      "confidence": 0.9231,
      "text": "Max Mustermann",
      "source": "ocr+geometry"
    }
  ],
  "graph": { "...S6 graph embedded here..." }
}
```

### Element field reference
| Field | Source | Notes |
|---|---|---|
| `id` | S7 sequential | `el_001`, `el_002` … after container filter |
| `section` | **S7 section resolver** | Priority: tightest enclosing `group_box` → S6 graph `parent_section` |
| `type` | S4/S5 | `text_input`, `dropdown`, `date_input`, `checkbox`, `radio`, `tab`, `button`, `label` |
| `label` | S5 (+ S6 anchor recovery) | `null` if absent |
| `value` | S5 | Trimmed string, else passthrough of bool/number |
| `state` | S5 | `filled` / `checked` / `active` / `enabled` / … |
| `checked` | S5 | Only populated for `checkbox` / `radio`; `null` otherwise |
| `bbox_pixel` | S4 | Integer `[x, y, w, h]` |
| `bbox_normalized` | S7 | `[nx, ny, nw, nh]` clamped to `[0, 1]`, 6 decimals |
| `confidence` | S7 | See below |
| `text` | S2 | Raw OCR text (omitted if empty) |
| `source` | S4 | `ocr+geometry`, `geometry+ocr`, etc. |

### Section resolution — dual source
```
section = tightest_enclosing_group_box_label   (pad=4 px)
       OR s6_graph.nodes[node_id].parent_section
```
This gives **two independent section signals**: S5's containment hierarchy *and* S6's header-based fallback. The first non-empty wins.

### Confidence scoring
| Case | Score |
|---|---|
| OCR confidence present (normalized /100 if needed) | `raw_conf` |
| `source == "ocr+geometry"` | **0.85** |
| `source == "geometry+ocr"` | **0.80** |
| Type ∈ {`checkbox`, `radio`, `group_box`, `panel`} | **0.75** |
| Default | **0.70** |

All scores are clamped to `[0.0, 1.0]` and rounded to 4 decimals.

### Visualization — `save_final_visualization()`
Draws only the **filtered, formatted** elements with state-aware colors:
- 🟠 inputs · 🟣 dropdowns · 🟢 checked · 🔵 unchecked · 🟩 buttons · 🟦 tabs · 🟩 labels
- Caption: `el_NNN <type> (<label prefix>)` or `[state]`

Outputs: `debug/<stem>/<stem>_ui.json` + `debug/<stem>/s7_<stem>_final_<run_id>.png`.

---

## 🗂️ Project Layout

```
project/
├── config.json                     # ⚙️ ALL thresholds & runtime
├── snapshot1.png
├── src/
│   ├── s0_initialization.py        # Runtime + OCR singleton
│   ├── s1_detect_theme.py
│   ├── s2_ocr_text_height.py
│   ├── s3_pre_process.py
│   ├── s4_geometry_and_classify.py # entry point
│   ├── s4_modules/
│   │   ├── s4_classify.py
│   │   ├── s4_visualize.py
│   │   └── (config / geometry / ocr helpers)
│   ├── s5_ui_state.py
│   ├── s6_graph.py                 # 🆕 anchor + section + k-NN graph
│   ├── s7_output.py                # 🆕 schema 1.0 payload + final vis
│   ├── benchmark_rapidocr.py
│   └── benchmark_tesseract.py
└── debug/
    ├── snapshot1/
    │   ├── s1_snapshot1_<run_id>.json
    │   ├── s2_ocr_<engine>_snapshot1_<run_id>.png
    │   ├── s3_snapshot1_borders_<run_id>.png
    │   ├── s4_snapshot1_<run_id>.json
    │   └── snapshot1_ui.json
    └── snapshot2/
        └── (artifacts for snapshot2)
```

---

## 🚀 Quick Start

```bash
# Process images sequentially; S0 initializes once for the batch.
python3 main.py snapshot1.png snapshot2.png

# Inspect the first image's output
cat debug/snapshot1/snapshot1_ui.json | jq '.summary'
```

The default `main.image_filenames` in `config.json` contains both sample images.
Set that value to any list of image paths, then run `python3 main.py` without
positional arguments to process the configured batch.

**Read the JSON, then read the PNG.** That is the whole debug loop.

---

## 🧪 Benchmarks

| Script | What it does |
|---|---|
| `benchmark_rapidocr.py` | Cold init → first inference → 5 warm → 10 measured → per-stage avg + memory (`psutil`) |
| `benchmark_tesseract.py` | First run + 3 warm runs |

Outputs: `debug/<stem>/benchmark_<engine>_<stem>.{json,png}` — full environment + `init_report` included.

> ⚡ **Adaptive resolution** (S2) is a **3–5× speedup** on 4K screenshots. Benchmark before touching it.

---

## 🛡️ Non-Negotiable Invariants

1. **`text_height` is the anchor.** No hardcoded pixel thresholds.
2. **`calibration_reliable` is a signal.** Be more conservative when `false`.
3. **Pass `raw_items` to S4** — phrase-merged items break geometry slicing.
4. **Dual-polarity in S3** — single-polarity broke on dark themes.
5. **Small morphology kernels** — heavy dilation fuses adjacent widgets.
6. **Straddle-splitting** for merged OCR is load-bearing.
7. **Containment-based hierarchy** (S5), *not* Y-based. Smallest-wins with area ≥ 1.2×.
8. **Cycle detection is mandatory** in hierarchy.
9. **`value_status`** distinguishes verified vs visual vs unreadable.
10. **Config-driven everywhere** — no magic numbers in code.
11. **Atomic PNG writes** — never leave half-written debug artifacts.
12. **S0 must run before any OCR stage** — singleton with engine-conflict detection.
13. **S6 anchors are auto-recovered** — never assume S4 already has every label wired to its widget.
14. **S7 filters containers by default** — action engine only needs leaves. `include_containers=True` to opt in.
15. **`bbox_normalized` is the resolution-independent contract** — pixel bbox is for vis/debug only.

---

## ⚠️ Known Limitations

### 🔧 Cross-cutting
- 🚨 **No regression dataset** — validated end-to-end on a **single** screenshot (`snapshot1.png`)
- Any heuristic fix can silently regress another scenario

### 🔧 S1
- Ambiguity band is currently a hint only — downstream ignores it

### 🔧 S2
- Visual text height noisy on heavily compressed frames

### 🔧 S3
- Thinwire blur can break contour continuity

### 🔧 S4
- `group_box` detection unreliable (faint borders dropped)
- No `radio` emission yet (S5 supports the state model)
- Rounded buttons may fail `min_rectangularity=0.78`
- Tab detection requires ≥ 2 siblings

### 🔧 S5
- Indeterminate via aspect > 2.0 is fragile
- Isolated buttons return `unknown` (needs sibling row)

### 🔧 S6
- ⚠️ **Hardcoded section headers** (`["patient", "Stay", "Discharge"]`) — **violates principle #10**; should move to `config.json`
- ⚠️ **Hardcoded distances** (25 px vertical / 250 px max label / 350 px section) — same
- ⚠️ **Hardcoded output `width/height`** (`2766 × 1656`) — should read from S4 metadata
- ⚠️ **Two parallel hierarchy systems** — S5's containment `parent_id` vs S6's header-based `parent_section`; they can disagree
- ⚠️ **Filename mismatch** — S6 saves `s6_graph.json` but S7 reads `s6_<stem>_graph.json`

### 🔧 S7
- Confidence scoring is **heuristic-based**, not config-driven (same violation)
- Section resolution favors `group_box` — when S4 drops the group box, it silently falls back to S6's header guess
- `el_NNN` IDs are **not stable across runs** if container filtering changes

---

## 🗺️ Roadmap

- [ ] Move S6 section headers + distances into `config.json`
- [ ] Resolve S5 hierarchy vs S6 `parent_section` — one source of truth
- [ ] Fix S6 `width/height` to read from S4 metadata
- [ ] Align S6 ↔ S7 filenames (`s6_<stem>_graph.json`)
- [ ] Emit `radio` from S4 (circularity check)
- [ ] Fix `group_box` detection in S3/S4 **or** generalize S5 hierarchy fallback
- [ ] Branch downstream confidence on `calibration_reliable=false`
- [ ] Gate S5 speculation on S1's `theme_ambiguous`
- [ ] Build a 20–50 screenshot regression set (light/dark · DPI · apps · Citrix)
- [ ] Wire the action engine to consume `s7_<stem>.json` directly

---

## 📜 Data Contracts (updated)

| From → To | Key fields |
|---|---|
| S0 → all | `ocr_engine`, `engine_name`, `init_report`, `runtime_config` |
| S1 → S2, S4, S5 | `detected_theme`, `theme_ambiguous` |
| S2 → S4 | `raw_items` (required), `phrase_items`, `initial_labels`, `text_height`, `calibration_reliable` |
| S3 → S4, **S6** | `border_img`, `text_mask`, **`initial_labels`** |
| S4 → S5, **S6** | `elements` (`type, bbox, text, label, confidence, source`) |
| S5 → S6, **S7** | `elements` (state-enriched), `hierarchy` |
| **S6 → S7** | `nodes[]` with `anchor`, `parent_section`, `neighbors` |
| **S7 → action engine** | `schema_version, screen, summary, elements[], graph` |

---

## 🤝 Contributing

**Before opening a PR, ask:**

- Does this change preserve the **text_height anchor**?
- Is it **config-driven** (no magic numbers)? *(S6 has technical debt here — don't add more.)*
- Does it emit a **debug artifact**?
- Have you **defended the geometry** — not just the output?
- Does it respect **stage boundaries** (S3 = preprocess, S4 = classify, S5 = state, S6 = graph, S7 = format)?
- If touching S6/S7, does the **schema stay backward-compatible**?

> The user iterates visually, reads JSON carefully, and reasons geometrically. **Bring geometry, not vibes.**

---

<p align="center">
  <sub>Deterministic · Inspectable · Offline · Config-driven · Schema-stable</sub><br/>
  <sub>Built for constraints that don't allow for "just add ML."</sub>
</p>