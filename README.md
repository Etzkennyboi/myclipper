# MyClipper

**Zero-API-key, all-rounder short-form video clipper & captioning engine for AI coding agents** (Claude Code, Codex / ChatGPT, Cursor, Antigravity, Gemini CLI, OpenCode).

Drop any **YouTube/Bilibili link** or **local video** and let your agent act as the editorial brain — picking 1 to 10+ viral clips, downloading **only the needed 720p sections (~98% less bandwidth)**, snapping cuts to exact word/silence/shot-cut boundaries, burning razor-sharp neon-glow captions (`Poppins-Black` 900 + big/small `*POWER*` contrast + active-word karaoke), normalizing audio to `-14 LUFS`, and verifying every output.

---

## Key Capabilities

- **Zero LLM API Key Required:** Your host AI agent reads the transcript, selects the clips, and proofreads captions — MyClipper handles all local media, alignment, framing, rendering, and verification.
- **Fast Link-First Engine (`--fast-url`):** Pulls captions (manual or auto-generated), chapters, and YouTube's **Most Replayed heatmap peaks** in ~4s (~0.3 MB), then downloads **only the chosen 720p clip sections (~4–5 MB per clip)** instead of a multi-GB full video. Automatically falls back to audio-only Whisper if a link has no captions.
- **Precision Word-Level Boundaries (`refine`):** Windowed `faster-whisper` (`word_timestamps=True, vad_filter=True`), contraction-tolerant anchor matching (`it'll` ↔ `it will`), FFmpeg silence & shot-cut snapping, and strict next-speaker bleed prevention.
- **Video X-Ray Classifier (`xray`):** 1–2s OpenCV 4.x YuNet + pre-burned subtitle detection (`solo_talking_head`, `two_speaker_wide`, `multi_speaker_panel`, `screen_or_gaming_facecam`, `screen_only`).
- **Razor-Sharp Viral Captions (`neon_glow_caps`):** `Poppins-Black` 900 ALL-CAPS, `1.22x` big/small `*POWER*` word pop, active-word karaoke tracking, `min_cue_sec=0.42s` anti-strobe merging, `<0.35s` backchannel filler drop, and `--caption-color red|yellow|green|cyan|magenta|auto`.
- **One-Command Captioning & QC:** `autoclip caption <clip.mp4>` and `autoclip verify <output.mp4>` with `-14 LUFS` broadcast loudness (`--loudnorm`).

---

## Quick Setup (Windows / macOS / Linux)

### 1. Clone & Install

**Windows (PowerShell):**
```powershell
git clone https://github.com/Etzkennyboi/myclipper.git
cd myclipper
.\skills\myclipper\scripts\setup.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/Etzkennyboi/myclipper.git
cd myclipper
bash ./skills/myclipper/scripts/setup.sh
```

> **Prerequisite:** `ffmpeg` (with `libass`) and Python 3.10+ installed on PATH.

### 2. Use With Any AI Agent

MyClipper ships standard entrypoints so every major agent discovers and understands it automatically:

| Agent | How It Discovers MyClipper |
|---|---|
| **Claude Code** | Reads `CLAUDE.md` + `skills/myclipper/SKILL.md` automatically (or install via `npx skills add Etzkennyboi/myclipper`) |
| **Codex / ChatGPT / OpenCode** | Reads `AGENTS.md` + `skills/myclipper/SKILL.md` automatically |
| **Cursor** | Reads `.cursor/rules/myclipper.mdc` + `skills/myclipper/SKILL.md` automatically |
| **Antigravity / Gemini CLI** | Copy `skills/myclipper/` into `~/.gemini/config/skills/myclipper/` (or open the repo as workspace) |

---

## Example Prompts (Once Installed)

- *"Use myclipper to clip 5 viral shorts from `https://youtu.be/...` at 720p"*
- *"Add neon glow captions to `clip_01.mp4` in yellow with `-14 LUFS` audio"*
- *"Clip 3 moments from `podcast.mp4` — don't cut great stories short just to stay under 60s"*

---

## Repository Layout

```text
myclipper/
├── README.md                          # Overview & cross-agent install guide
├── AGENTS.md                          # Universal agent entrypoint (Codex/GPT/Antigravity)
├── CLAUDE.md                          # Claude Code entrypoint
├── .cursor/rules/myclipper.mdc        # Cursor auto-discovery rule
├── skills/myclipper/                  # Portable Agent Skill package
│   ├── SKILL.md                       # Main agent runbook (Agent Skills spec)
│   ├── scripts/
│   │   ├── myclipper_cli.py           # Portable CLI: `doctor` & `clip-url` (1–10+ clips)
│   │   ├── setup.ps1                  # Windows one-command setup
│   │   └── setup.sh                   # macOS/Linux one-command setup
│   ├── references/
│   │   ├── editorial_rubric.md        # Virality > duration rubric, heatmap, anchors
│   │   └── caption_styles.md          # neon_glow_caps, color presets, *POWER* markup
│   ├── resources/neon_glow_caps/      # Self-contained template + Poppins-Black.ttf
│   └── examples/sample_plan.json      # Multi-scene & single-scene plan example
├── backend/                           # Core clipping, alignment, X-Ray & rendering engine
├── scripts/                           # Template factory & verification tools
└── templates-catalog/                 # 29+ dynamic HTML/CSS/ONNX caption templates
```
