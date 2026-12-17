# Claude Code Instructions — MyClipper

This repository is **MyClipper**, a zero-API-key short-form video clipper and captioning engine.

When the user asks to clip videos from a URL or local file, add viral captions, refine clip boundaries, or check rendered outputs:

1. Read [`skills/myclipper/SKILL.md`](./skills/myclipper/SKILL.md) first and follow its workflow.
2. Follow [`AGENTS.md`](./AGENTS.md) for core operational rules (zero API key, `--fast-url` + 720p section downloads, virality > duration scoring, word-level boundary anchors, `neon_glow_caps`, `-14 LUFS` `loudnorm`, and `autoclip verify`).
3. Run `python skills/myclipper/scripts/myclipper_cli.py doctor` if you need to check runtime readiness (OpenCV 4.x, Playwright, `pysubs2`, `faster-whisper`, `yt-dlp`, `neon_glow_caps`).
