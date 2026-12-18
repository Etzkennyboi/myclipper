#!/usr/bin/env python3
"""MyClipper portable, location-independent CLI (doctor, ingest, refine, render, caption, verify, clip-url)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent


def _detect_default_repo() -> Path:
    env_repo = os.environ.get("MYCLIPPER_REPO")
    if env_repo:
        return Path(env_repo).expanduser().resolve()
    home_file = Path.home() / ".myclipper_home"
    if home_file.is_file():
        saved = Path(home_file.read_text(encoding="utf-8").strip()).expanduser()
        if (saved / "backend").is_dir():
            return saved.resolve()
    # Inside <repo>/.claude/skills/myclipper/scripts/myclipper_cli.py
    for parent in SKILL_ROOT.parents:
        if (parent / "backend").is_dir():
            return parent.resolve()
    if (Path.cwd() / "backend").is_dir():
        return Path.cwd().resolve()
    return SKILL_ROOT.parent.parent


DEFAULT_REPO = _detect_default_repo()
DEFAULT_DATA_DIR = Path(os.environ.get("MYCLIPPER_DATA_DIR", str(DEFAULT_REPO / "data")))
DEFAULT_OUT_DIR = Path(os.environ.get("MYCLIPPER_OUT_DIR", str(Path.cwd() / "exports")))


def _bootstrap_env(repo: Path, data_dir: Path) -> None:
    os.environ["AUTOCLIP_DATA_DIR"] = str(data_dir)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def _ensure_bundled_template(data_dir: Path) -> bool:
    src = SKILL_ROOT / "assets" / "neon_glow_caps"
    dst = data_dir / "templates" / "neon_glow_caps"
    if not dst.is_dir() and src.is_dir():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        return True
    return False


def _venv_python(repo: Path) -> str:
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        cand = repo / rel
        if cand.is_file():
            return str(cand)
    return sys.executable


def _passthrough_backend_cli(args: argparse.Namespace, extra: list[str]) -> int:
    repo = Path(args.repo).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    _ensure_bundled_template(data_dir)
    py = _venv_python(repo)
    cmd = [py, "-m", "backend.cli", "--data-dir", str(data_dir), *extra]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    res = subprocess.run(cmd, cwd=str(repo), env=env)
    return int(res.returncode)


def cmd_doctor(args: argparse.Namespace) -> int:
    repo = Path(args.repo).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    _bootstrap_env(repo, data_dir)
    installed_now = _ensure_bundled_template(data_dir)

    checks: dict[str, Any] = {
        "repo": str(repo),
        "repo_exists": (repo / "backend").is_dir(),
        "data_dir": str(data_dir),
        "installed_neon_glow_caps_now": installed_now,
        "packages": {},
    }
    for pkg in ("cv2", "playwright", "pysubs2", "yt_dlp", "faster_whisper", "onnxruntime"):
        try:
            mod = __import__(pkg)
            checks["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:  # noqa: BLE001
            checks["packages"][pkg] = f"MISSING ({type(exc).__name__})"

    cv2_ver = str(checks["packages"].get("cv2", ""))
    checks["opencv_4x_ok"] = cv2_ver.startswith("4.")

    try:
        from backend.services.studio.templates import registry

        checks["neon_glow_caps_valid"] = bool(registry.is_valid_style("neon_glow_caps"))
    except Exception as exc:  # noqa: BLE001
        checks["neon_glow_caps_valid"] = False
        checks["registry_error"] = str(exc)

    all_ok = (
        checks["repo_exists"]
        and checks["opencv_4x_ok"]
        and checks["neon_glow_caps_valid"]
        and all(not str(v).startswith("MISSING") for v in checks["packages"].values())
    )
    checks["ok"] = all_ok
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


def _clip_bounds(clip: dict[str, Any]) -> tuple[float, float]:
    if clip.get("scenes"):
        starts = [float(s["start"]) for s in clip["scenes"]]
        ends = [float(s["end"]) for s in clip["scenes"]]
        return min(starts), max(ends)
    return float(clip["start"]), float(clip["end"])


def cmd_clip_url(args: argparse.Namespace) -> int:
    repo = Path(args.repo).expanduser().resolve()
    data_dir = Path(args.data_dir).expanduser().resolve()
    _bootstrap_env(repo, data_dir)
    _ensure_bundled_template(data_dir)

    from backend.services.clip_boundary_engine import (
        _load_local_whisper_model,
        refine_plan_data,
        verify_rendered_video,
    )
    from backend.services.link_ingest import download_clip_section
    from backend.services.studio import render as studio_render, store
    from backend.services.video_classifier import classify_video_xray
    from backend.services.zero_key_pipeline import _shift_plan_timestamps, render_from_plan

    plan_path = Path(args.plan).expanduser().resolve()
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    clips = plan_data.get("clips") or []
    if not clips:
        raise ValueError("Plan JSON contains no clips.")

    raw_dir = store.directory(args.project_id) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    model = _load_local_whisper_model(args.whisper_model)
    results: list[dict[str, Any]] = []

    for idx, clip in enumerate(clips, 1):
        s_min, s_max = _clip_bounds(clip)
        sec_path = raw_dir / f"sec_{idx}_{int(s_min)}_{int(s_max)}.mp4"
        offset_path = raw_dir / f"{sec_path.stem}.offset.json"
        if not sec_path.is_file():
            _, win_start = download_clip_section(
                args.url,
                s_min,
                s_max,
                sec_path,
                pad_sec=args.pad_sec,
                max_height=args.max_height,
                browser=args.browser,
            )
            offset_path.write_text(json.dumps({"win_start": win_start}), encoding="utf-8")
        else:
            win_start = float(json.loads(offset_path.read_text(encoding="utf-8-sig"))["win_start"])

        input_mp4 = raw_dir / "input.mp4"
        shutil.copy2(sec_path, input_mp4)
        info = studio_render._probe(input_mp4)
        dur = float(info.get("duration") or 0.0)
        xray = classify_video_xray(input_mp4, sample_count=8)

        single_plan = {
            "clips": [clip],
            "platforms": plan_data.get("platforms") or [args.platform],
            "template": args.template or plan_data.get("template") or "neon_glow_caps",
            "subtitles": plan_data.get("subtitles", True),
            "dynamic_captions": plan_data.get("dynamic_captions", True),
            "snap_boundaries": False,
            "brand_outro": plan_data.get("brand_outro", False),
        }
        shifted = _shift_plan_timestamps(single_plan, win_start)
        dyn_srt = raw_dir / "dynamic_captions.srt"
        refined, audits = refine_plan_data(
            input_mp4,
            shifted,
            video_duration=dur if dur > 0 else None,
            detect_cuts=not args.no_shot_cuts,
            whisper_model=model,
            dynamic_srt_out=dyn_srt,
        )
        rendered = render_from_plan(
            args.project_id,
            refined,
            export_kits=False,
            out_dir=args.out_dir,
            normalize_audio=not args.no_loudnorm,
            caption_color=args.caption_color,
        )
        out = rendered["outputs"][0]
        qc = verify_rendered_video(Path(out.get("exported_path") or out["video_path"]))
        results.append({"index": idx, "xray": xray, "audits": audits, "output": out, "verify": qc})

    summary = {
        "ok": all(r["verify"].get("ok") for r in results),
        "project_id": args.project_id,
        "clip_count": len(results),
        "results": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="myclipper", description="MyClipper portable helper CLI")
    parser.add_argument("--repo", default=str(DEFAULT_REPO), help="MyClipper repository path")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="MyClipper data directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="Verify MyClipper runtime, OpenCV 4.x, Playwright, and neon_glow_caps")
    d.set_defaults(func=cmd_doctor)

    cu = sub.add_parser("clip-url", help="Download 720p sections, X-Ray, refine, render, and verify 1-10+ clips")
    cu.add_argument("url", help="YouTube or Bilibili URL")
    cu.add_argument("--project-id", required=True, help="project_id returned by ingest --fast-url")
    cu.add_argument("--plan", required=True, help="Path to plan JSON with 1-10+ clips")
    cu.add_argument("--max-height", type=int, default=720, help="Max download height (default 720)")
    cu.add_argument("--pad-sec", type=float, default=8.0, help="Section padding seconds (default 8.0)")
    cu.add_argument("--platform", default="youtube_shorts", help="Fallback platform (default youtube_shorts)")
    cu.add_argument("--template", default="neon_glow_caps", help="Template ID (default neon_glow_caps)")
    cu.add_argument("--caption-color", default="auto", choices=["red", "yellow", "green", "cyan", "magenta", "auto"])
    cu.add_argument("--whisper-model", default="base", help="Local Whisper model for word alignment (base / small.en)")
    cu.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Clean export directory")
    cu.add_argument("--browser", choices=["chrome", "edge", "firefox", "safari"], help="Optional cookie browser")
    cu.add_argument("--no-shot-cuts", action="store_true", help="Skip shot-cut detection")
    cu.add_argument("--no-loudnorm", action="store_true", help="Skip -14 LUFS loudness normalization")
    cu.set_defaults(func=cmd_clip_url)

    for passthrough_cmd in ("ingest", "refine", "render", "caption", "verify", "xray"):
        p = sub.add_parser(passthrough_cmd, add_help=False)
        p.set_defaults(func=lambda a, _c=passthrough_cmd, _rest=None: _passthrough_backend_cli(a, [_c, *unknown]))

    args, unknown = parser.parse_known_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
