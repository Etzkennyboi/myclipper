# MyClipper Editorial Rubric (1–10+ Clips)

Never skim raw SRT cues once and guess coarse timestamps. Always follow this 3-stage editorial process.

## Stage 1 — Topic, Heatmap & Turn Segmentation
- When ingesting a URL (`--fast-url`), inspect **Most Replayed `heatmap_peaks`** and **`chapters`** first — peaks highlight where real viewers rewatched most.
- Separate **interviewer questions** from **guest answers** (watch for `>>` speaker turns and question marks).
- Identify **self-contained beats** that make complete sense to a cold viewer with zero prior context.

## Stage 2 — Virality-First Candidate Scoring (Not Just Duration)
Shortlist 2x as many candidates as requested (e.g., 10–15 candidates when asked for 5 clips) and score each `1–5`:

| Criterion | 5/5 Standard | Red Flags |
|---|---|---|
| **Cold-Open Hook (0–3s)** | Stops the scroll immediately with curiosity, tension, a bold claim, or a tight 2–4s host question | Opens mid-thought ("And that's why...", "Yeah, so...") |
| **Self-Contained Context** | Cold viewer understands the stakes within 3 seconds | Depends on unnamed earlier stories or inside jokes |
| **Narrative Arc** | Clear setup → concrete example/turn → emotional or intellectual payoff | Rambling musings with no resolution |
| **Clean Payoff Ending** | Lands on a decisive punchline, twist, or mic-drop line | Trails off or bleeds into the next question/speaker |
| **Natural Length (Virality > Duration)** | **Never chop a great story short just to stay under 60s.** A complete **60–150s+** story often beats a rushed `<60s` clip (YouTube Shorts supports up to 3 min; TikTok/Reels 60–90s+). Use multi-scene `scenes` arrays to jump-cut filler tangents or pair `[Question] -> [Answer]`. | Artificial 45s cuts that kill the payoff, or dead-air bloat |

## Stage 3 — Word-Level Anchor Refinement & Backchannel Guard
Always include `start_text` and `end_text` anchors (3–7 distinctive words) on every scene:
- `clip_boundary_engine.py` runs windowed `faster-whisper` (`word_timestamps=True, vad_filter=True`), handles English contractions (`it'll` ↔ `it will`), snaps to silence/shot-cuts, and clamps strictly before the next speaker.
- `build_dynamic_caption_cues()` enforces `min_cue_sec=0.42s`, drops isolated `<0.35s` backchannel flashes (`"all right"`, `"yeah"`, `"okay"`), and runs `auto_tag_power_words()` (`*WORD*` on numbers, stakes, contrast words, and final punchlines).
- Before rendering, verify `audits`: `start_matched: true`, `end_matched: true`, and zero next-speaker bleed.
