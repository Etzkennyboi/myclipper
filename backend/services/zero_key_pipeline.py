"""Zero-LLM split pipeline for external AI subscriptions (Track 2).

Allows host AI agents (Claude Code, Codex CLI, Cursor, Gemini CLI, DeepSeek
Harness, etc.) to use their own subscription quota for transcript analysis,
highlight selection, and copywriting while delegating all local media download,
local transcription, template rendering, cover typography, and publish-kit
packaging to AutoClip with ZERO LLM API calls.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.core.failure_logging import failure_logger
from backend.services.platform_strategy import platform_aliases

logger = failure_logger(__name__)

ALLOWED_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".webm", ".avi"})
ALLOWED_URL_DOMAINS = ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")
PLATFORM_ALIASES = platform_aliases()


class ExternalSceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = Field(default="片段", max_length=120)
    start_text: Optional[str] = Field(default=None, max_length=200)
    end_text: Optional[str] = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def valid_range(self):
        if self.end - self.start < 0.5:
            raise ValueError("每个片段时长至少需要 0.5 秒")
        return self


class ExternalClipSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: Optional[str] = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    title: str = Field(min_length=1, max_length=200)
    start: Optional[float] = Field(default=None, ge=0)
    end: Optional[float] = Field(default=None, gt=0)
    start_text: Optional[str] = Field(default=None, max_length=200)
    end_text: Optional[str] = Field(default=None, max_length=200)
    scenes: Optional[list[ExternalSceneSpec]] = Field(default=None, max_length=30)
    hook: str = Field(default="", max_length=120)
    cover_title: str = Field(default="", max_length=120)
    caption: str = Field(default="", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def normalize_scenes(self):
        if not self.scenes:
            if self.start is None or self.end is None:
                raise ValueError("每条切片必须提供 start/end 或 scenes 数组")
            self.scenes = [
                ExternalSceneSpec(
                    start=self.start,
                    end=self.end,
                    label=self.title[:120],
                    start_text=self.start_text,
                    end_text=self.end_text,
                )
            ]
        return self


class ExternalRenderPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clips: list[ExternalClipSpec] = Field(min_length=1, max_length=20)
    platforms: list[str] = Field(default_factory=lambda: ["douyin"], min_length=1, max_length=16)
    template: Optional[str] = Field(default=None, max_length=80)
    subtitles: bool = True
    brand_outro: bool = False
    snap_boundaries: bool = False
    dynamic_captions: bool = True


_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def _hms_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt_cues(srt_path: Path) -> list[dict[str, Any]]:
    """Parse an SRT file into compact [{index, start, end, text}] cues."""
    if not srt_path.is_file():
        return []
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        match = None
        time_idx = -1
        for i, line in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(line)
            if m:
                match = m
                time_idx = i
                break
        if not match:
            continue
        start = round(_hms_to_sec(*match.groups()[:4]), 3)
        end = round(_hms_to_sec(*match.groups()[4:]), 3)
        text = " ".join(lines[time_idx + 1 :]).strip()
        if not text:
            continue
        cues.append({"index": len(cues) + 1, "start": start, "end": end, "text": text})
    return cues


def _validate_source(source: str, srt_path: Optional[str]) -> tuple[Optional[str], Optional[Path], Optional[Path]]:
    parsed = urlparse(source)
    url: Optional[str] = None
    video: Optional[Path] = None
    if parsed.scheme in ("http", "https"):
        host = (parsed.hostname or "").lower()
        if (
            parsed.scheme != "https"
            or parsed.username
            or parsed.password
            or not any(host == d or host.endswith("." + d) for d in ALLOWED_URL_DOMAINS)
        ):
            raise ValueError("仅支持 HTTPS 的 B 站或 YouTube 视频链接")
        url = source
    else:
        video = Path(source).expanduser().resolve()
        if not video.is_file():
            raise FileNotFoundError(f"视频不存在: {video}")
        if video.suffix.lower() not in ALLOWED_VIDEO_SUFFIXES:
            raise ValueError(f"不支持的视频格式: {video.suffix}")

    subtitle: Optional[Path] = None
    if srt_path:
        subtitle = Path(srt_path).expanduser().resolve()
        if not subtitle.is_file() or not (0 < subtitle.stat().st_size <= 4 * 1024 * 1024):
            raise ValueError("字幕文件不存在、为空或超过 4 MB")
    return url, video, subtitle


def _run_local_transcription(video_path: Path, output_srt: Path) -> Optional[str]:
    """Run local ASR (SenseVoice or Whisper) with zero cloud/LLM calls. Returns engine name or None."""
    try:
        from backend.services import sensevoice_runtime

        sv = sensevoice_runtime.status()
        if sv.get("status") == "ready":
            srt_text = sensevoice_runtime.transcribe_to_srt(str(video_path))
            if srt_text and srt_text.strip():
                output_srt.write_text(srt_text, encoding="utf-8")
                return "sensevoice_local"
    except Exception as exc:  # noqa: BLE001
        logger.debug("SenseVoice local transcription skipped: %s", type(exc).__name__)

    try:
        from backend.utils.speech_recognizer import generate_subtitle_for_video

        generated = generate_subtitle_for_video(video_path, output_path=output_srt, method="auto")
        if generated and Path(generated).is_file() and Path(generated).stat().st_size > 0:
            if Path(generated).resolve() != output_srt.resolve():
                shutil.copy2(generated, output_srt)
            return "whisper_local"
    except Exception as exc:  # noqa: BLE001
        logger.debug("Whisper local transcription skipped: %s", type(exc).__name__)
    return None


def _download_source_url(url: str, raw_dir: Path, *, browser: Optional[str] = None) -> tuple[Path, Optional[Path]]:
    """Download an HTTPS YouTube/Bilibili video into raw_dir without calling any LLM."""
    from backend.services.studio import jobs

    downloader = getattr(jobs, "_download_url", None)
    if callable(downloader):
        video_path = downloader(url, raw_dir, browser=browser)
        srt_candidate = raw_dir / "input.srt"
        return Path(video_path), (srt_candidate if srt_candidate.is_file() else None)

    import yt_dlp
    from backend.services.link_ingest import _pick_best_subtitle_file, vtt_to_srt_text

    outtmpl = str(raw_dir / "input.%(ext)s")
    langs = ["en", "zh-Hans", "zh"]
    ydl_opts: dict[str, Any] = {
        "outtmpl": outtmpl,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": langs,
        "subtitlesformat": "srt/vtt/best",
    }
    if browser:
        ydl_opts["cookiesfrombrowser"] = (browser,)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = Path(ydl.prepare_filename(info))
        if not filename.is_file():
            mp4 = filename.with_suffix(".mp4")
            if mp4.is_file():
                filename = mp4
    target = raw_dir / "input.mp4"
    if filename.resolve() != target.resolve() and filename.is_file():
        shutil.move(str(filename), str(target))
    srt_target = raw_dir / "input.srt"
    if not srt_target.is_file():
        best_sub = _pick_best_subtitle_file(raw_dir, langs)
        if best_sub is not None:
            if best_sub.suffix.lower() == ".srt":
                shutil.copy2(best_sub, srt_target)
            else:
                converted = vtt_to_srt_text(best_sub.read_text(encoding="utf-8", errors="replace"))
                if converted.strip():
                    srt_target.write_text(converted, encoding="utf-8")
    return target, (srt_target if srt_target.is_file() else None)


def _extract_keyframes(video_path: Path, out_dir: Path, duration: float, count: int = 8) -> list[str]:
    """Extract low-res JPEG keyframes for host agents that want visual context."""
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    if duration <= 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_path()
    saved: list[str] = []
    step = duration / max(1, count + 1)
    for idx in range(1, count + 1):
        at = round(step * idx, 2)
        dst = out_dir / f"frame_{idx:02d}_{int(at)}s.jpg"
        cmd = [
            ffmpeg, "-y", "-ss", str(at), "-i", str(video_path),
            "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "5", str(dst),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=20)
        if res.returncode == 0 and dst.is_file():
            saved.append(str(dst))
    return saved


def prepare_media(
    source: str,
    *,
    name: Optional[str] = None,
    srt_path: Optional[str] = None,
    browser: Optional[str] = None,
    transcribe: bool = True,
    extract_keyframes: bool = False,
    fast_url: bool = False,
    max_preview_cues: int = 120,
) -> dict[str, Any]:
    """Step 1 (Zero LLM calls): Ingest video, probe metadata, extract/generate local SRT."""
    from backend.core.database import SessionLocal, create_tables
    from backend.schemas.project import ProjectCreate
    from backend.services.link_ingest import inspect_url_fast
    from backend.services.local_runner import RunRequest, place_video
    from backend.services.project_service import ProjectService
    from backend.services.studio import render as studio_render
    from backend.services.studio import store

    url, local_video, subtitle = _validate_source(source, srt_path)
    if browser not in (None, "chrome", "edge", "firefox", "safari"):
        raise ValueError("不支持的浏览器类型")

    create_tables()
    url_signals: dict[str, Any] = {}
    video_file: Optional[Path] = None
    with SessionLocal() as db:
        project = ProjectService(db).create_project(
            ProjectCreate(
                name=name or (local_video.stem if local_video else "Zero-key media"),
                project_type="default",
                source_url=url,
                settings={"zero_key_pipeline": True, "fast_url": bool(fast_url and url)},
            )
        )
        project_id = str(project.id)
        raw_dir = store.directory(project_id) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        if url and fast_url:
            url_signals = inspect_url_fast(url, raw_dir, browser=browser)
            if url_signals.get("title") and not name:
                project.name = str(url_signals["title"])[:180]
            if subtitle:
                shutil.copy2(subtitle, raw_dir / "input.srt")
            meta_dir = store.directory(project_id) / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            (meta_dir / "url_signals.json").write_text(
                json.dumps(url_signals, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        elif url:
            video_file, downloaded_srt = _download_source_url(url, raw_dir, browser=browser)
            if subtitle:
                shutil.copy2(subtitle, raw_dir / "input.srt")
            elif downloaded_srt and downloaded_srt.is_file() and not (raw_dir / "input.srt").is_file():
                shutil.copy2(downloaded_srt, raw_dir / "input.srt")
        else:
            assert local_video is not None
            video_file = Path(
                place_video(
                    RunRequest(
                        video=local_video,
                        srt=subtitle,
                        name=project.name,
                        project_id=project_id,
                        register_db=False,
                    )
                )
            )
        if video_file is not None:
            project.video_path = str(video_file)
        db.commit()

    if video_file is not None and video_file.is_file():
        info = studio_render._probe(video_file)
        duration = float(info.get("duration") or 0.0)
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
    else:
        duration = float(url_signals.get("duration_sec") or 0.0)
        width = int(url_signals.get("width") or 0)
        height = int(url_signals.get("height") or 0)

    srt_file = raw_dir / "input.srt"
    transcription_engine: Optional[str] = (
        url_signals.get("subtitle_source") if (url and fast_url and srt_file.is_file()) else ("provided" if srt_file.is_file() else None)
    )
    if not srt_file.is_file() and transcribe and url and fast_url:
        from backend.services.link_ingest import download_audio_only

        audio_file = download_audio_only(url, raw_dir / "input_audio.m4a", browser=browser)
        transcription_engine = _run_local_transcription(audio_file, srt_file)
    elif not srt_file.is_file() and transcribe and video_file is not None and video_file.is_file():
        transcription_engine = _run_local_transcription(video_file, srt_file)

    cues = parse_srt_cues(srt_file) if srt_file.is_file() else []
    keyframes = (
        _extract_keyframes(video_file, store.directory(project_id) / "keyframes", duration)
        if (extract_keyframes and video_file is not None and video_file.is_file())
        else []
    )

    result: dict[str, Any] = {
        "ok": True,
        "project_id": project_id,
        "video_path": str(video_file) if video_file is not None else None,
        "srt_path": str(srt_file) if srt_file.is_file() else None,
        "transcription_engine": transcription_engine,
        "duration_sec": round(duration, 3),
        "width": width,
        "height": height,
        "cue_count": len(cues),
        "transcript_preview": cues[:max_preview_cues],
        "transcript_truncated": len(cues) > max_preview_cues,
        "keyframes": keyframes,
        "llm_calls": 0,
    }
    if url and fast_url:
        result["fast_url"] = True
        result["chapters"] = url_signals.get("chapters") or []
        result["heatmap_peaks"] = url_signals.get("heatmap_peaks") or []
    return result


def _grab_frame_jpeg(video_path: Path, at_sec: float) -> Optional[bytes]:
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    cmd = [
        get_ffmpeg_path(), "-ss", str(max(0.0, at_sec)), "-i", str(video_path),
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=20)
    if res.returncode == 0 and res.stdout:
        return res.stdout
    return None


def _render_local_cover(
    video_path: Path,
    at_sec: float,
    title: str,
    strategy_id: str,
    dst: Path,
) -> Optional[Path]:
    """Generate a local typography cover with zero LLM/image-gen calls."""
    try:
        from backend.services.studio import cover_design

        frame = _grab_frame_jpeg(video_path, at_sec)
        if not frame:
            return None
        w, h = cover_design.size_for(strategy_id)
        lines = cover_design.headline_lines(cover_design.clean_cover_headline(title))
        img_bytes = cover_design.design(frame, width=w, height=h, title_lines=lines)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(img_bytes)
        return dst
    except Exception as exc:  # noqa: BLE001
        logger.warning("Zero-key local cover skipped: %s", type(exc).__name__)
        return None


def _resolve_project_video(project_id: str) -> Path:
    from backend.services.studio import store

    raw_dir = store.directory(project_id) / "raw"
    for candidate in (raw_dir / "input.mp4", *sorted(raw_dir.glob("input.*"))):
        if candidate.is_file() and candidate.suffix.lower() in ALLOWED_VIDEO_SUFFIXES:
            return candidate
    try:
        from backend.core.database import SessionLocal
        from backend.models.project import Project

        with SessionLocal() as db:
            proj = db.get(Project, project_id)
            if proj and proj.video_path and Path(proj.video_path).is_file():
                return Path(proj.video_path)
    except Exception:  # noqa: BLE001
        pass
    raise FileNotFoundError(f"找不到项目 {project_id} 的源视频，请先调用 prepare_media")


def _resolve_project_source_url(project_id: str) -> Optional[str]:
    try:
        from backend.core.database import SessionLocal
        from backend.models.project import Project

        with SessionLocal() as db:
            proj = db.get(Project, project_id)
            if proj and proj.source_url:
                return str(proj.source_url)
    except Exception:  # noqa: BLE001
        pass
    return None


def _shift_plan_timestamps(plan_data: dict[str, Any], offset_sec: float) -> dict[str, Any]:
    import copy

    if abs(offset_sec) < 1e-6:
        return plan_data
    shifted = copy.deepcopy(plan_data)
    for clip in shifted.get("clips") or []:
        if clip.get("scenes"):
            for sc in clip["scenes"]:
                sc["start"] = max(0.0, round(float(sc["start"]) - offset_sec, 3))
                sc["end"] = max(0.5, round(float(sc["end"]) - offset_sec, 3))
        elif clip.get("start") is not None and clip.get("end") is not None:
            clip["start"] = max(0.0, round(float(clip["start"]) - offset_sec, 3))
            clip["end"] = max(0.5, round(float(clip["end"]) - offset_sec, 3))
    return shifted


def _resolve_video_or_download_sections(
    project_id: str,
    plan_data: dict[str, Any],
) -> tuple[Path, dict[str, Any], float]:
    """Return (video_path, adjusted_plan_data, section_offset_sec).

    If the project was ingested with --fast-url and has no full input.mp4 yet,
    downloads only the padded bounding span covering the plan's clips.
    """
    try:
        return _resolve_project_video(project_id), plan_data, 0.0
    except FileNotFoundError:
        source_url = _resolve_project_source_url(project_id)
        if not source_url:
            raise
        from backend.services.link_ingest import download_clip_section
        from backend.services.studio import store

        starts: list[float] = []
        ends: list[float] = []
        for clip in plan_data.get("clips") or []:
            if clip.get("scenes"):
                for sc in clip["scenes"]:
                    starts.append(float(sc["start"]))
                    ends.append(float(sc["end"]))
            elif clip.get("start") is not None and clip.get("end") is not None:
                starts.append(float(clip["start"]))
                ends.append(float(clip["end"]))
        if not starts or not ends:
            raise
        min_s, max_e = min(starts), max(ends)
        raw_dir = store.directory(project_id) / "raw"
        sec_path = raw_dir / f"section_{int(min_s)}_{int(max_e)}.mp4"
        if not sec_path.is_file():
            _, win_start = download_clip_section(source_url, min_s, max_e, sec_path, pad_sec=10.0)
            (raw_dir / f"{sec_path.stem}.offset.json").write_text(
                json.dumps({"win_start": win_start}), encoding="utf-8"
            )
        else:
            meta_f = raw_dir / f"{sec_path.stem}.offset.json"
            win_start = json.loads(meta_f.read_text(encoding="utf-8")).get("win_start", 0.0) if meta_f.is_file() else max(0.0, round(min_s - 10.0, 2))
        return sec_path, _shift_plan_timestamps(plan_data, float(win_start)), float(win_start)


def refine_plan(
    project_id: str,
    plan_data: dict[str, Any],
    *,
    detect_cuts: bool = True,
    whisper_model: str = "base",
) -> dict[str, Any]:
    """Refine clip/scene boundaries in a plan using word-level alignment, silence, and shot cuts."""
    from backend.services.clip_boundary_engine import refine_plan_data
    from backend.services.studio import render as studio_render, store

    # Validate incoming plan structure before alignment.
    ExternalRenderPlan.model_validate(plan_data)
    video_path, working_plan, _offset = _resolve_video_or_download_sections(project_id, plan_data)
    info = studio_render._probe(video_path)
    duration = float(info.get("duration") or 0.0)
    dynamic_srt = store.directory(project_id) / "raw" / "dynamic_captions.srt"

    refined_plan, audits = refine_plan_data(
        video_path,
        working_plan,
        video_duration=duration if duration > 0 else None,
        detect_cuts=detect_cuts,
        whisper_model_name=whisper_model,
        dynamic_srt_out=dynamic_srt,
    )
    return {
        "ok": True,
        "project_id": project_id,
        "plan": refined_plan,
        "audits": audits,
        "dynamic_srt_path": str(dynamic_srt) if dynamic_srt.is_file() else None,
        "llm_calls": 0,
    }


def render_from_plan(
    project_id: str,
    plan_data: dict[str, Any],
    *,
    export_kits: bool = True,
    out_dir: Optional[str] = None,
    normalize_audio: bool = False,
    whisper_model: str = "base",
    caption_color: Optional[str] = None,
) -> dict[str, Any]:
    """Step 2 (Zero LLM calls): Render clips, local covers, and publish kits from an external plan."""
    from backend.services.clip_boundary_engine import (
        export_clean_copy,
        normalize_clip_loudness,
        refine_plan_data,
        resolve_caption_color,
    )
    from backend.services.platform_strategy import platform_strategy
    from backend.services.studio import publish_kit, render as studio_render, store
    from backend.services.studio.models import Draft, Scene
    from backend.services.studio.templates import registry as template_registry

    plan = ExternalRenderPlan.model_validate(plan_data)
    video_path, working_plan, _offset = _resolve_video_or_download_sections(project_id, plan_data)
    plan = ExternalRenderPlan.model_validate(working_plan)
    info = studio_render._probe(video_path)
    duration = float(info.get("duration") or 0.0)

    boundary_audits: list[dict[str, Any]] = []
    dynamic_srt_path = store.directory(project_id) / "raw" / "dynamic_captions.srt"
    if plan.snap_boundaries:
        refined_data, boundary_audits = refine_plan_data(
            video_path,
            working_plan,
            video_duration=duration if duration > 0 else None,
            whisper_model_name=whisper_model,
            dynamic_srt_out=dynamic_srt_path if plan.dynamic_captions else None,
        )
        plan = ExternalRenderPlan.model_validate(refined_data)
    srt_override = dynamic_srt_path if (plan.dynamic_captions and dynamic_srt_path.is_file()) else None

    html_template = plan.template
    if html_template and not template_registry.is_valid_style(html_template):
        raise ValueError(f"不支持或未安装的剪辑模板: {html_template}")

    normalized_platforms = [PLATFORM_ALIASES.get(p.strip().lower(), p.strip().lower()) for p in plan.platforms]
    export_target_dir = Path(out_dir).expanduser().resolve() if out_dir else None
    root = store.directory(project_id)
    studio_out_dir = root / "output" / "studio"
    studio_out_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[dict[str, Any]] = []
    for idx, clip in enumerate(plan.clips, 1):
        clip_id = clip.id or f"clip_{idx}"
        scenes = [
            Scene(id=f"{clip_id}_s{s_idx}", label=sc.label, start=sc.start, end=sc.end)
            for s_idx, sc in enumerate(clip.scenes or [], 1)
        ]
        if duration > 0:
            for sc in scenes:
                if sc.start >= duration:
                    raise ValueError(f"切片 {clip_id} 起点 {sc.start}s 超出视频时长 {duration:.1f}s")
                if sc.end > duration + 0.5:
                    raise ValueError(f"切片 {clip_id} 终点 {sc.end}s 超出视频时长 {duration:.1f}s")

        mid_sec = scenes[0].start + (scenes[0].end - scenes[0].start) * 0.35
        for platform_id in normalized_platforms:
            strategy = platform_strategy(platform_id)
            aspect = "portrait" if strategy.aspect == "portrait" else ("landscape" if strategy.aspect == "landscape" else "original")
            job_id = f"zk_{clip_id}_{platform_id}_{uuid.uuid4().hex[:8]}"
            draft = Draft(
                id=f"draft_{clip_id}_{platform_id}",
                title=clip.title,
                hook=clip.hook,
                scenes=scenes,
                language="source",  # Never invoke LLM translation inside render_draft.
                aspect=aspect,
                layout="crop" if aspect == "portrait" else "fit",
                subtitles=plan.subtitles,
                html_template=html_template,
            )
            render_result = studio_render.render_draft(
                project_id,
                video_path,
                draft,
                job_id,
                lambda _pct, _msg="": None,
                brand_outro=plan.brand_outro,
                html_template=html_template,
                safe_area=platform_id,
                requested_template=html_template,
                srt_override=srt_override,
            )
            rendered_video = studio_out_dir / f"{job_id}.mp4"
            if normalize_audio and rendered_video.is_file():
                normalize_clip_loudness(rendered_video)
            exported_path: Optional[Path] = None
            if export_target_dir is not None and rendered_video.is_file():
                exported_path = export_clean_copy(
                    rendered_video, export_target_dir, clip.title, platform=platform_id
                )
            cover_path = _render_local_cover(
                video_path,
                mid_sec,
                clip.cover_title or clip.title,
                platform_id,
                studio_out_dir / f"{job_id}_cover.jpg",
            )
            post = {
                "title": clip.title,
                "caption": clip.caption or clip.title,
                "tags": clip.tags,
            }
            kit_path: Optional[Path] = None
            if export_kits and rendered_video.is_file():
                fp = hashlib.sha256(f"{job_id}:{clip.title}".encode("utf-8")).hexdigest()[:12]
                kit_dir = studio_out_dir / "publish-kits"
                kit_dst = kit_dir / f"{clip_id}-{platform_id}-{fp}.zip"
                publish_kit.export_kit_file(
                    kit_dst,
                    rendered_video,
                    cover_path,
                    post,
                    strategy.label,
                    english=(strategy.audience_language == "en"),
                )
                kit_path = kit_dst

            outputs.append(
                {
                    "clip_id": clip_id,
                    "platform": platform_id,
                    "job_id": job_id,
                    "title": clip.title,
                    "video_path": str(rendered_video),
                    "exported_path": str(exported_path) if exported_path else None,
                    "cover_path": str(cover_path) if cover_path else None,
                    "kit_path": str(kit_path) if kit_path else None,
                    "post": post,
                    "render": render_result,
                }
            )

    payload: dict[str, Any] = {
        "ok": True,
        "project_id": project_id,
        "outputs": outputs,
        "clip_count": len(outputs),
        "llm_calls": 0,
    }
    if boundary_audits:
        payload["boundary_audits"] = boundary_audits
    return payload


def caption_video(
    source: str,
    *,
    template: str = "neon_glow_caps",
    platform: str = "youtube_shorts",
    srt_path: Optional[str] = None,
    whisper_model: str = "base",
    out_dir: Optional[str] = None,
    normalize_audio: bool = False,
    title: Optional[str] = None,
    caption_color: Optional[str] = None,
) -> dict[str, Any]:
    """One-command pipeline: ingest a pre-cut clip, align word-level dynamic captions, render, and verify."""
    import tempfile as _tf
    from backend.services.clip_boundary_engine import (
        _extract_audio_window,
        _load_local_whisper_model,
        align_audio_window,
        build_dynamic_caption_cues,
        verify_rendered_video,
        write_dynamic_srt,
    )
    from backend.services.studio import store

    media = prepare_media(source, name=title, srt_path=srt_path, transcribe=False)
    project_id = str(media["project_id"])
    duration = float(media["duration_sec"] or 0.0)
    if duration <= 0.5:
        raise ValueError(f"视频时长过短或无法读取: {duration}s")

    raw_dir = store.directory(project_id) / "raw"
    video_path = Path(media["video_path"])
    dyn_srt = raw_dir / "dynamic_captions.srt"

    if srt_path:
        src_srt = Path(srt_path).expanduser().resolve()
        shutil.copy2(src_srt, dyn_srt)
        shutil.copy2(src_srt, raw_dir / "input.srt")
        cue_count = len(parse_srt_cues(dyn_srt))
    else:
        model = _load_local_whisper_model(whisper_model)
        with _tf.TemporaryDirectory(prefix="autoclip_cap_") as td:
            wav = _extract_audio_window(video_path, 0.0, duration, Path(td) / "clip.wav")
            words = align_audio_window(wav, 0.0, whisper_model=model)
        cues = build_dynamic_caption_cues(words, 0.0, duration, max_words_per_cue=3, max_chars=20, min_cue_sec=0.42)
        write_dynamic_srt(cues, dyn_srt)
        shutil.copy2(dyn_srt, raw_dir / "input.srt")
        cue_count = len(cues)

    clip_title = title or Path(source).stem
    plan_data = {
        "clips": [
            {
                "id": "captioned_clip",
                "title": clip_title,
                "start": 0.0,
                "end": duration,
                "hook": "",
                "cover_title": clip_title,
                "caption": clip_title,
                "tags": ["shorts", template],
            }
        ],
        "platforms": [platform],
        "template": template,
        "subtitles": True,
        "dynamic_captions": True,
        "snap_boundaries": False,
        "brand_outro": False,
    }
    rendered = render_from_plan(
        project_id,
        plan_data,
        export_kits=False,
        out_dir=out_dir,
        normalize_audio=normalize_audio,
        whisper_model=whisper_model,
        caption_color=caption_color,
    )
    out = rendered["outputs"][0]
    target_for_verify = Path(out.get("exported_path") or out["video_path"])
    qc = verify_rendered_video(target_for_verify)
    return {
        "ok": bool(qc.get("ok")),
        "project_id": project_id,
        "cue_count": cue_count,
        "dynamic_srt_path": str(dyn_srt),
        "output": out,
        "verify": qc,
        "llm_calls": 0,
    }
