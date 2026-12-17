---
name: myclipper
description: >-
  MyClipper — zero-API-key, all-rounder short-form video clipper and captioning
  engine for any AI agent (Claude Code, Codex/GPT, Cursor, Antigravity, Gemini CLI).
  Use this skill whenever the user wants to clip 1 to 10+ viral shorts from a
  YouTube/Bilibili URL or local long video, add razor-sharp neon-glow captions
  to an existing clip, refine clip boundaries to the exact word, or verify clips.
---

# MyClipper

Turn any YouTube/Bilibili link or local video into ready-to-post 9:16 Shorts/Reels with **zero LLM API calls** (you, the host agent, act as the editorial brain) and **~98% less bandwidth** on links via 720p section-only downloads.

## Environment & Preflight

All commands run from the repository root (or set `MYCLIPPER_REPO` / `MYCLIPPER_DATA_DIR` / `MYCLIPPER_OUT_DIR`):

- **Virtualenv Python:** `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (macOS/Linux)
- **CLI Binary:** `.venv/Scripts/autoclip.exe` (Windows) or `.venv/bin/autoclip` (macOS/Linux) — or `python -m backend.cli`
- **Data Dir:** `./data` (always pass `--data-dir ./data` so local Whisper models, hardware encoder cache, and `neon_glow_caps` are used)
- **Default Export Dir:** `./exports` (or user-requested folder via `--out-dir`)

If this is a fresh machine or any dependency/template is missing, run setup first:
- **Windows:** `.\skills\myclipper\scripts\setup.ps1`
- **macOS/Linux:** `bash ./skills/myclipper/scripts/setup.sh`
- **Verify anytime:** `python ./skills/myclipper/scripts/myclipper_cli.py doctor`

---

## Choose Your Workflow

### 1. YouTube / Bilibili Link → 1–10+ Clips (Recommended, ~98% Data Savings)

1. **Fast-Ingest (~4s, ~0.3 MB, no full video download):**
   ```bash
   autoclip --data-dir ./data ingest "<URL>" --fast-url
   ```
   Returns `project_id`, `srt_path`, `chapters`, and `heatmap_peaks` (automatically falls back to audio-only Whisper if a link has no captions).
2. **Select Clips Using the Editorial Rubric:**
   Read [editorial_rubric.md](./references/editorial_rubric.md) and score candidates by **virality & story completeness (never force a great 60–150s story under 60s)**. Write a plan JSON matching [sample_plan.json](./examples/sample_plan.json) with exact `start_text` and `end_text` anchors.
3. **One-Command Section Download → X-Ray → Word Refine → Render → Verify:**
   ```bash
   python ./skills/myclipper/scripts/myclipper_cli.py clip-url "<URL>" \
     --project-id "<PROJECT_ID>" \
     --plan "<PLAN_JSON>" \
     --max-height 720 \
     --template neon_glow_caps \
     --caption-color auto \
     --out-dir ./exports
   ```
   For each clip, this downloads **only the padded 720p section (~4–5 MB)**, runs Video X-Ray (`solo_talking_head`, `two_speaker_wide`, `multi_speaker_panel`, `screen_or_gaming_facecam`, pre-burned subtitle check), snaps exact word/silence/shot-cut boundaries, auto-tags `*POWER*` words (dropping `<0.35s` backchannel flashes), normalizes audio to `-14 LUFS`, exports clean filenames, and runs `autoclip verify`.

### 2. Pre-Cut Short Clip → Add Viral Captions (One Command)

```bash
autoclip --data-dir ./data caption "<CLIP.mp4>" \
  --template neon_glow_caps \
  --caption-color auto \
  --loudnorm \
  --out-dir ./exports
```
Optional flags: `--srt <proofread.srt>` (with inline `*WORD*` highlights), `--whisper-model small.en` (higher accuracy on jargon/names), `--title "Clean Title"`.

### 3. Local Long Video → 1–10+ Clips

1. `autoclip --data-dir ./data ingest "<LOCAL_VIDEO.mp4>"` (transcript is cached in the project).
2. Select clips per [editorial_rubric.md](./references/editorial_rubric.md) and write `draft_plan.json`.
3. `autoclip --data-dir ./data refine "<PROJECT_ID>" --plan draft_plan.json --out refined_plan.json` — inspect `audits` (`start_matched`, `end_matched`, `excluded_prev_word`, `excluded_next_word`).
4. `autoclip --data-dir ./data render "<PROJECT_ID>" --plan refined_plan.json --template neon_glow_caps --caption-color auto --loudnorm --out-dir ./exports --no-kits`.
5. `autoclip verify "<EXPORTED_MP4>"`.

---

## References & Bundled Assets

- **Editorial Selection & Scoring:** [references/editorial_rubric.md](./references/editorial_rubric.md)
- **Caption Styling, Colors & Templates:** [references/caption_styles.md](./references/caption_styles.md)
- **Plan JSON Example:** [examples/sample_plan.json](./examples/sample_plan.json)
- **Bundled Default Template:** [resources/neon_glow_caps/](./resources/neon_glow_caps/)

## Verification Checklist Before Delivering

- Confirm `verify.ok == true` and `warnings == []` on every exported `.mp4`.
- Confirm `downgraded == false` (`neon_glow_caps` rendered natively via Playwright).
- Confirm `start_matched` / `end_matched` and clean `excluded_prev_word` / `excluded_next_word` (zero next-speaker bleed).
- Return exact exported file paths to the user.
