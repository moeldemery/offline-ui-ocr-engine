# Brag Plan: Offline UI OCR Engine

## What is this app?
A deterministic, offline-only UI element detection pipeline that reconstructs a structured, hierarchical, action-ready view of any Citrix-rendered screenshot — **with zero ML, zero training data, zero internet, and ≤1 GB RAM on CPU-only hardware.**

## The angle
The punchline isn't what it *adds* — it's what it *refuses*. No GPUs. No cloud. No labels. No fine-tuning. Just pure deterministic CV that runs on a 2015 office PC and emits a stable JSON schema a downstream action engine can drive directly. It's the "unreasonable effectiveness of classical CV" — engineered for constraints that don't allow "just add ML."

## Hook (first 2-3 seconds)
Black screen. White text types out character-by-character with mechanical key ticks:
> **Pixel-only. CPU-only. Zero internet. Zero labeled data.**

Then a hard cut to the pipeline diagram — 7 stages (S0→S7) lighting up in sequence, each with its debug PNG flashing for a single frame.

## Key moments (the middle)
1. **S3 Dual-Polarity Borders** — The same screenshot, two polarities: light-on-dark and dark-on-light Canny edges overlaid. "One polarity misses what the other catches. We run both."
2. **S4 Classification in Action** — Contours → candidates → OCR association → typed elements. Watch a checkbox, dropdown, and text input get classified in real time. Color-coded by type.
3. **S6 Relationship Graph** — Every element knows its label (anchor), its section (parent), and its 3 nearest neighbors. The graph draws itself: red double-lines for right anchors, blue for left, yellow for sections, grey for neighbors.

## Outro / punchline
The final JSON schema appears on screen — `schema_version: "1.0"`, normalized bboxes, confidence scores, embedded graph. One line holds:
> **No ML. Deterministic. Inspectable. Config-driven. Schema-stable.**
Then the logo: **Offline UI OCR Engine** — small, bottom-right. Fade to black.

## User flow worth showing
Load screenshot → S0 initializes OCR singleton → S1 detects theme → S2 runs OCR + calibrates text_height → S3 extracts dual-polarity borders + text mask → S4 classifies every contour → S5 infers state + builds containment hierarchy → S6 builds anchor/section/neighbor graph → S7 emits schema 1.0 JSON + final visualization. **Entry → 7 deterministic stages → action-ready output.**

## Tone
- Preset: `polished`
- Creative direction: quiet premium product film for engineering constraints
- Interpretation: Fewer scenes, longer holds. Confidence through restraint. Typography is serious (Inter/IBM Plex Sans). Transitions are soft crossfades or clean slides. Music is a warm, sparse bed — present but never loud. SFX are tasteful and motion-matched. No jokes, no chaos, no filler.

## Format: landscape — 1920x1080
## Duration: 20 seconds

## Visual identity (from the project)
- Background: `#0d1117` (GitHub dark / near-black)
- Accent: `#58a6ff` (GitHub blue — primary), `#f78166` (coral — secondary), `#3fb950` (green — success), `#d29922` (amber — warning)
- Text: `#e6edf3` (primary), `#8b949e` (secondary/muted)
- Display font: `IBM Plex Sans` (fallback: `Inter`, then `system-ui`)
- Body font: `IBM Plex Mono` (fallback: `JetBrains Mono`, then `monospace`)
- Strongest visual element: The 7-stage pipeline diagram + the debug PNG sequence (borders → masks → classified → graph → final)

## Share copy (draft)
What if UI automation didn't need ML, internet, or labeled data? Just pixels.

## Audio direction
- Role: warm bed with sparse professional accents
- Music: `assets/music/happy-beats-business-moves.mp3` (bundled, CC BY 4.0) — warm, upbeat but restrained, ~110 BPM
- Music treatment: Fade in under hook (0.5s), hold at 0.35 volume through middle, fade under final logo (last 1.5s). Let the final SFX ring over music tail.
- Music cue guidance: Bundled preset at `<skill-dir>/assets/music/cues/happy-beats-business-moves.json` — 110 BPM, strong cues at 2.1s, 8.4s, 14.7s, 19.2s. Target hook transition at 2.1s, graph reveal at 8.4s, JSON schema reveal at 14.7s, logo at 19.2s.
- Audio-reactive treatment: subtle; use RMS to make pipeline stage cards and the final schema card breathe (opacity 0.95→1.0), not to add waveform bars.
- SFX posture: sparse; motion-matched; professional restraint
- Audio-coupled moments:
  - Scene 1 (hook): character-by-character typing with subtle key ticks
  - Scene 2 (pipeline): each stage card arrives on a beat (beat-grid)
  - Scene 3 (S3 borders): dual-polarity flash — two soft "whoosh" hits
  - Scene 4 (S4 classify): card-by-card sequential reveal (3 cards) on beat-grid
  - Scene 5 (S6 graph): graph edges draw with subtle "connect" ticks per edge type
  - Scene 6 (outro): schema card lands on strong cue, final logo hit
- Restraint rule: Music never exceeds 0.4 volume. No SFX on text that isn't being typed or revealed. Silence beats noise.

## Storyboard

### Scene 1 — Hook — 3s
Black screen. White text types out character-by-character:
> **Pixel-only. CPU-only. Zero internet. Zero labeled data.**
Each character arrives with a subtle mechanical key tick (beat-grid aligned). Final period holds 1.0s.
Sequential/interaction: yes — character-by-character typing simulation
Audio intent: tension → release. The typing builds anticipation; the hold lands the claim.
Audio-coupled idea: typed text with key ticks on beat-grid
Music: warm bed fades in under first character (0.5s fade), holds at 0.35
Transition mood: hard cut → Scene 2

### Scene 2 — Pipeline Reveal — 4s
The 7-stage pipeline diagram (from README) appears center-screen. Stage cards (S0–S7) arrive one by one, left to right, each on a consecutive beat (beat-grid). Each card shows stage name + 3-word responsibility: "S0 Init", "S1 Theme", "S2 OCR", "S3 Borders", "S4 Classify", "S5 State", "S6 Graph", "S7 Output". Arrows between cards draw themselves after all cards land.
Sequential/interaction: yes — 8 cards arrive sequentially on beat-grid (7 stages + final output)
Audio intent: steady, confident. Each arrival feels deliberate.
Audio-coupled idea: card sequence on beat-grid
Music: continues at 0.35
Transition mood: soft crossfade → Scene 3

### Scene 3 — S3 Dual-Polarity Borders — 3s
Split screen: left = light-on-dark Canny, right = dark-on-light Canny. Same screenshot. Both animate in simultaneously with a soft "whoosh" each. Center text: **"Dual-polarity. One misses what the other catches. We run both."** Text holds 2.0s settled.
Sequential/interaction: none (simultaneous reveal)
Audio intent: revelation. The visual proof of the claim.
Audio-coupled idea: two whoosh SFX on polarity reveal; text holds with subtle music swell
Music: holds at 0.35, slight swell under text
Transition mood: clean slide → Scene 4

### Scene 4 — S4 Classification — 4s
The classified visualization (s4_snapshot1_classified.png style): color-coded contours with type labels. Three element cards pop in sequentially on beat-grid: 🟠 **text_input** "Geburtsdatum", 🟣 **dropdown** "Land", 🟢 **checkbox** "checked". Each card shows type icon + label + confidence. Background shows the full classified screenshot dimmed.
Sequential/interaction: yes — 3 element cards arrive sequentially on beat-grid
Audio intent: precision. Each classification feels earned.
Audio-coupled idea: card sequence on beat-grid; soft "pop" per card
Music: holds at 0.35
Transition mood: soft crossfade → Scene 5

### Scene 5 — S6 Relationship Graph — 3s
The S6 graph visualization draws itself: nodes appear first (type-colored rectangles with id:type), then edges animate in grouped by kind — **anchors** (red/blue double lines), **parent sections** (yellow solid), **neighbors** (grey solid). Center caption: **"Every element knows its label, its section, its 3 nearest peers."** Holds 1.5s settled.
Sequential/interaction: yes — nodes appear, then edge groups draw sequentially
Audio intent: connection. The graph *builds* itself.
Audio-coupled idea: subtle connect ticks per edge group (anchor → section → neighbor)
Music: holds at 0.35
Transition mood: dramatic crossfade → Scene 6

### Scene 6 — Outro: Schema 1.0 — 3s
The final JSON schema card (from S7 output) slides in from bottom. Key fields highlight sequentially on beat-grid: `schema_version: "1.0"`, `bbox_normalized: [0.0434, 0.2053, ...]`, `confidence: 0.9231`, `graph: { ... }`. Final line holds:
> **No ML. Deterministic. Inspectable. Config-driven. Schema-stable.**
Logo: **Offline UI OCR Engine** (small, bottom-right, IBM Plex Sans). Fade to black.
Sequential/interaction: yes — 4 JSON fields highlight sequentially on beat-grid, then final line holds
Audio intent: landing. The proof is in the schema.
Audio-coupled idea: field highlights on beat-grid; final line + logo hit on strong cue (19.2s)
Music: fades under final 1.5s (0.35 → 0). Final SFX rings over music tail.
Transition mood: fade to black

## Music mood for this video: warm, upbeat but restrained
## Audio summary: Warm bed enters under hook, holds steady through pipeline, swells slightly under S3 revelation, stays professional through classification and graph build, fades under final schema so the logo hit lands clean.