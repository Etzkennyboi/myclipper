# Claude Code Instructions — MyClipper

This repository is **MyClipper**, a zero-API-key short-form video clipper and captioning engine.

The `/myclipper` skill is installed at [`.claude/skills/myclipper/SKILL.md`](./.claude/skills/myclipper/SKILL.md).

When the user asks to clip videos from a URL or local file, add viral captions, refine clip boundaries, or check rendered outputs:

1. Read [`.claude/skills/myclipper/SKILL.md`](./.claude/skills/myclipper/SKILL.md) first and follow its workflow.
2. Run `python .claude/skills/myclipper/scripts/myclipper_cli.py doctor` if you need to check runtime readiness (OpenCV 4.x, Playwright, `pysubs2`, `faster-whisper`, `yt-dlp`, `neon_glow_caps`).
