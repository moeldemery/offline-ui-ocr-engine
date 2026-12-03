# Hyperframes Composition Brief: Offline UI OCR Engine

## Objective
Create a short launch-style brag video for Offline UI OCR Engine.

## Output
- Composition directory: `brag-output-2026-12-02-0030/composition/`
- Rendered video: `brag-output-2026-12-02-0030/brag.mp4`
- Format: landscape — 1920x1080
- Duration: 20 seconds

## Source Material
- Project root: `/Users/macbookairm1/Documents/offline-ui-ocr-engine`
- Primary files read: `README.md`, `src/s0_initialization.py` through `src/s7_output.py`, `config.json`
- Product name: Offline UI OCR Engine
- Tagline / strongest claim: **Pixel-only. CPU-only. Zero internet. Zero labeled data.**
- Key UI or visual moment to recreate: The 7-stage pipeline diagram (S0→S7) + debug PNG sequence (dual-polarity borders, classified elements, relationship graph, final schema)
- Copy that must appear verbatim:
  - Pixel-only. CPU-only. Zero internet. Zero labeled data.
  - No ML. Deterministic. Inspectable. Config-driven. Schema-stable.
  - Dual-polarity. One misses what the other catches. We run both.
  - Every element knows its label, its section, its 3 nearest peers.

## Creative Direction
- Tone preset: `polished`
- Creative direction: quiet premium product film for engineering constraints
- Interpretation: Fewer scenes, longer holds. Confidence through restraint. Typography is serious (Inter/IBM Plex Sans). Transitions are soft crossfades or clean slides. Music is a warm, sparse bed — present but never loud. SFX are tasteful and motion-matched. No jokes, no chaos, no filler.
- Angle: The punchline isn't what it adds — it's what it refuses. No GPUs. No cloud. No labels. No fine-tuning. Just pure deterministic CV that runs on a 2015 office PC and emits a stable JSON schema a downstream action engine can drive directly.
- Hook: Black screen. White text types out character-by-character with mechanical key ticks: "Pixel-only. CPU-only. Zero internet. Zero labeled data." Then a hard cut to the pipeline diagram.
- Outro / punchline: The final JSON schema appears on screen — schema_version: "1.0", normalized bboxes, confidence scores, embedded graph. One line holds: "No ML. Deterministic. Inspectable. Config-driven. Schema-stable." Then the logo: Offline UI OCR Engine — small, bottom-right. Fade to black.
- Avoid:
  - Generic SaaS language
  - Abstract filler visuals
  - Unrelated visual redesign

## Visual Identity
- Background: `#0d1117` (GitHub dark / near-black)
- Text: `#e6edf3` (primary), `#8b949e` (secondary/muted)
- Accent: `#58a6ff` (GitHub blue — primary), `#f78166` (coral — secondary), `#3fb950` (green — success), `#d29922` (amber — warning)
- Display font: `IBM Plex Sans` (fallback: `Inter`, then `system-ui`)
- Body font: `IBM Plex Mono` (fallback: `JetBrains Mono`, then `monospace`)
- Visual references from the project: The 7-stage pipeline diagram + the debug PNG sequence (borders → masks → classified → graph → final)

## Storyboard
Use the storyboard in `brag-output-2026-12-02-0030/brag-plan.md` as the creative contract.

Scene summary:
1. Hook — 3s — Character-by-character typing of the four constraints
2. Pipeline Reveal — 4s — 8 stage cards arrive sequentially on beat-grid
3. S3 Dual-Polarity Borders — 3s — Split screen Canny edges, center text holds
4. S4 Classification — 4s — 3 element cards pop in sequentially on beat-grid
5. S6 Relationship Graph — 3s — Graph draws itself: nodes then edge groups
6. Outro: Schema 1.0 — 3s — JSON fields highlight on beat-grid, final line + logo

## Audio
- Audio role: warm bed with sparse professional accents
- Audio arc: Warm bed enters under hook, holds steady through pipeline, swells slightly under S3 revelation, stays professional through classification and graph build, fades under final schema so the logo hit lands clean.
- Music: `happy-beats-business-moves-vol-1-by-ende-dot-app.mp3`
- Music treatment: Fade in under hook (0.5s), hold at 0.35 volume through middle, fade under final logo (last 1.5s). Let the final SFX ring over music tail.
- Music cue guidance: Bundled preset at `assets/music/happy-beats-business-moves-vol-1-by-ende-dot-app.music-cues.json` — 120 BPM, strong cues at 16.0s, 17.0s, 17.5s, 18.0s, 18.5s, 19.0s, 19.5s, 20.0s, 20.5s, 21.0s, 22.0s, 23.0s, 23.5s, 24.5s, 25.0s, 25.5s, 26.0s, 26.5s. Target: hook transition at ~2-3s (first strong beat after intro), graph reveal at ~8-9s (strong cues at 8.0s, 8.5s), JSON schema reveal at ~14-15s (strong cues at 14.0s, 14.5s, 15.0s), logo at ~19-20s (strong cues at 19.0s, 19.5s, 20.0s).
- Audio-reactive treatment: subtle; use RMS to make pipeline stage cards and the final schema card breathe (opacity 0.95→1.0), not to add waveform bars.
- SFX selection guidance: sparse; motion-matched; professional restraint. Card sounds for card-like reveals, short announcement cues for major payoffs, key/click sounds for text or user actions, and restraint when the edit is already busy. Use lower high-frequency-risk sounds for repeated or polished moments.
- Audio-coupled moments:
  - Scene 1 (hook): character-by-character typing with subtle key ticks on beat-grid
  - Scene 2 (pipeline): 8 cards arrive sequentially on beat-grid
  - Scene 3 (S3 borders): dual-polarity flash — two soft "whoosh" hits
  - Scene 4 (S4 classify): 3 element cards arrive sequentially on beat-grid
  - Scene 5 (S6 graph): edges draw with subtle "connect" ticks per edge group
  - Scene 6 (outro): 4 JSON fields highlight on beat-grid; final line + logo hit on strong cue
- Audio files: copy the chosen music and any Hyperframes-selected SFX into `brag-output-2026-12-02-0030/composition/assets/`

## Hyperframes Instructions
Load the composition-building Hyperframes skills — `hyperframes` (composition contract + `data-*` timing, `references/format.md`; motion, eases and seek-safe keyframes in `references/motion.md`; look in `references/look.md`), `hyperframes-registry` (ready-made effects, transitions, titles), `media-use` (music, SFX, audio-reactive data), and `hyperframes-cli` (lint/check/render). /brag is its own workflow: skip the `hyperframes` storyline step: don't read `references/types/*` or `references/story.md`, don't propose storylines, and don't write a `SPEC.md`. The brag plan and composition brief replace them, including the LOOK line `references/look.md` asks for. Also skip its `usage`, `history`, `feedback` and REVIEW.md steps; `check` is brag's gate. Do not route into its generic launch-video workflow. Prefer native Hyperframes conventions over anything in `/brag`.

Requirements:
- Show at least one real UI, copy, or visual element from the source project.
- Keep all text readable in the final render.
- Keep the video within 15-25 seconds.
- Include the planned music/SFX layer unless audio was explicitly disabled or documented as intentionally silent.
- Treat `/brag` audio notes as guidance, not a fixed cue sheet. Choose SFX after the visual animation exists.
- Treat music cue metadata as optional timing hints. Hyperframes decides exact animation timing and should ignore cues that hurt readability, scene pacing, or the product story.
- Major reveals may move toward nearby strong cues within about 0.15s. Smaller entrances may align to nearby beat points within about 0.10s. Use only 1-3 strong cue locks in a 15-25s video unless the edit clearly benefits from more.
- Use SFX to support motion and interaction: card sounds for card-like reveals, short announcement cues for major payoffs, key/click sounds for text or user actions, and restraint when the edit is already busy.
- Honor planned music treatment such as fade-outs, ducking, beat-aligned reveals, or letting a final SFX ring over the music, using the best Hyperframes-supported implementation.
- When music is present and the treatment is not `none`, consider Hyperframes audio-reactive workflow: extract audio data and use RMS/frequency bands for subtle, brand-specific motion. Good targets are glow, depth, background warmth, card presence, title emphasis, or other existing visual elements. Avoid waveform/equalizer visuals, musical-note graphics, generic particle systems, strobing, or heavy pulsing.
- Use local assets for audio and any required runtime/media dependencies when possible.
- Run `hyperframes check` before render — it is brag's single gate.
- Keep creation and rendering local. Remote or publishing workflows require a separate explicit user request.