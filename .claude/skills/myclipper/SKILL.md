---
name: myclipper
description: >-
  Zero-API-key, all-rounder short-form video clipper and neon-glow captioning
  engine. Use when the user asks to clip 1 to 10+ viral shorts from a YouTube
  or Bilibili URL or local video, add neon-glow captions to an existing clip,
  refine clip boundaries to the exact word, or verify rendered clips.
allowed-tools:
  - Read
  - Write
  - Bash
---

# MyClipper

Turn any YouTube/Bilibili link or local video into ready-to-post 9:16 Shorts/Reels with **zero LLM API calls** (you, the host agent, act as the editorial brain) and **~98% less bandwidth** on links via 720p section-only downloads.

## Step 0: Locate & Verify Runtime (Works From Any Directory)

Every helper lives in `scripts/myclipper_cli.py` relative to this `SKILL.md` (referred to below as `<SKILL_DIR>`). It automatically locates the MyClipper engine repo via `MYCLIPPER_REPO`, `~/.myclipper_home`, or the parent directory.

Run `doctor` first if you haven't verified the environment in this session:

```bash
python "<SKILL_DIR>/scripts/myclipper_cli.py" doctor
```

If `doctor` reports missing dependencies or templates, run setup:
- **Windows:** `powershell -ExecutionPolicy Bypass -File "<SKILL_DIR>/scripts/setup.ps1"`
- **macOS/Linux:** `bash "<SKILL_DIR>/scripts/setup.sh"`

---

## Choose Your Workflow

### Workflow A: YouTube / Bilibili Link → 1–10+ Clips (Recommended, ~98% Data Savings)

1. **Fast-Ingest (~4s, ~0.3 MB, no full video download):**
   ```bash
   python "<SKILL_DIR>/scripts/myclipper_cli.py" ingest "<URL>" --fast-url
   ```
   Returns `project_id`, `srt_path`, `chapters`, and `heatmap_peaks` (falls back to audio-only Whisper automatically if a link has no captions).
2. **Select Clips Using the Editorial Rubric:**
   Read [references/editorial_rubric.md](./references/editorial_rubric.md) and score candidates by **virality & story completeness (never force a great 60–150s story under 60s)**. Write a plan JSON matching [examples/sample_plan.json](./examples/sample_plan.json) with exact `start_text` and `end_text` anchors.
3. **Download 720p Sections → X-Ray → Word Refine → Render → Verify:**
   ```bash
   python "<SKILL_DIR>/scripts/myclipper_cli.py" clip-url "<URL>" \
     --project-id "<PROJECT_ID>" \
     --plan "<PLAN_JSON>" \
     --max-height 720 \
     --template neon_glow_caps \
     --caption-color auto \
     --out-dir "<EXPORT_DIR>"
   ```

### Workflow B: Pre-Cut Short Clip → Add Viral Captions (One Command)

```bash
python "<SKILL_DIR>/scripts/myclipper_cli.py" caption "<CLIP.mp4>" \
  --template neon_glow_caps \
  --caption-color auto \
  --loudnorm \
  --out-dir "<EXPORT_DIR>"
```
Optional flags: `--srt <proofread.srt>` (with inline `*WORD*` highlights), `--whisper-model small.en` (higher accuracy on jargon/names), `--title "Clean Title"`.

### Workflow C: Local Long Video → 1–10+ Clips

1. `python "<SKILL_DIR>/scripts/myclipper_cli.py" ingest "<LOCAL_VIDEO.mp4>"`
2. Select clips per [references/editorial_rubric.md](./references/editorial_rubric.md) and write `draft_plan.json`.
3. `python "<SKILL_DIR>/scripts/myclipper_cli.py" refine "<PROJECT_ID>" --plan draft_plan.json --out refined_plan.json`
4. `python "<SKILL_DIR>/scripts/myclipper_cli.py" render "<PROJECT_ID>" --plan refined_plan.json --template neon_glow_caps --caption-color auto --loudnorm --out-dir "<EXPORT_DIR>" --no-kits`
5. `python "<SKILL_DIR>/scripts/myclipper_cli.py" verify "<EXPORTED_MP4>"`

---

## References & Bundled Assets

- **Editorial Selection & Scoring:** [references/editorial_rubric.md](./references/editorial_rubric.md)
- **Caption Styling, Colors & Templates:** [references/caption_styles.md](./references/caption_styles.md)
- **Plan JSON Example:** [examples/sample_plan.json](./examples/sample_plan.json)
- **Bundled Default Template:** [assets/neon_glow_caps/](./assets/neon_glow_caps/)

## Verification Checklist Before Delivering

- Confirm `verify.ok == true` and `warnings == []` on every exported `.mp4`.
- Confirm `downgraded == false` (`neon_glow_caps` rendered natively via Playwright).
- Confirm `start_matched` / `end_matched` and zero next-speaker bleed.
- Return exact exported file paths to the user.
