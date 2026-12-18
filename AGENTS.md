# MyClipper — Agent Instructions

This repository is **MyClipper**, a zero-API-key, all-rounder video clipper and captioning engine designed to be operated by any AI agent (Claude Code, Codex/GPT, Cursor, Antigravity, Gemini CLI, OpenCode).

## Immediate Entrypoint
Whenever the user asks to clip videos from a YouTube/Bilibili URL or local file, add viral captions, refine clip boundaries, or verify rendered outputs, **read and follow [`.claude/skills/myclipper/SKILL.md`](./.claude/skills/myclipper/SKILL.md)**.

## Core Rules for All Agents
1. **Zero API Keys Needed:** You (the host agent) read the transcript and choose the clips. Never ask the user for an OpenAI/DashScope/Gemini API key to clip videos.
2. **Link-First Efficiency:** For YouTube/Bilibili URLs, always start with `python .claude/skills/myclipper/scripts/myclipper_cli.py ingest "<URL>" --fast-url` (~4s, ~0.3 MB) and then run `python .claude/skills/myclipper/scripts/myclipper_cli.py clip-url ... --max-height 720` so only the chosen ~60–120s sections are downloaded (~98% bandwidth savings).
3. **Virality Over Duration:** Score candidates by cold-open hook, self-contained arc, and payoff — **never** chop a great 60–150s story short just to stay under 60s.
4. **Word-Level Precision:** Always provide `start_text` and `end_text` anchors and verify `start_matched` / `end_matched` so clips never cut mid-word or bleed into the next speaker.
5. **Default Style & QC:** Use `--template neon_glow_caps --caption-color auto --loudnorm` and verify every rendered `.mp4` with `verify` before delivering.
6. **Preflight:** If any dependency or template is missing, run `./.claude/skills/myclipper/scripts/setup.ps1` (Windows) or `bash ./.claude/skills/myclipper/scripts/setup.sh` (macOS/Linux), then verify with `python .claude/skills/myclipper/scripts/myclipper_cli.py doctor`.
