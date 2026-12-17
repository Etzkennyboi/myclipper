"""Fast Link-First ingest engine for YouTube and Bilibili URLs (zero LLM calls).

Enables two-stage URL clipping:
1. `inspect_url_fast`: pulls metadata, manual OR auto-generated subtitles (converted
   to clean SRT), YouTube chapters, and Most Replayed heatmap peaks in ~3-5 seconds
   WITHOUT downloading the full video.
2. `download_clip_sections`: downloads only the chosen padded clip ranges via
   `yt-dlp --download-sections` (~5 MB instead of 150 MB-1 GB).
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

_VTT_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def _vtt_ts_to_srt(h: Optional[str], m: str, s: str, ms: str) -> str:
    return f"{int(h or 0):02d}:{int(m):02d}:{int(s):02d},{int(ms):03d}"


def vtt_to_srt_text(vtt_text: str) -> str:
    """Convert WebVTT subtitle text (including YouTube auto-subs) to clean deduplicated SRT."""
    blocks = re.split(r"\r?\n\r?\n+", vtt_text.strip())
    out_cues: list[tuple[str, str, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION", "KIND:", "LANGUAGE:")):
            continue
        match = None
        time_idx = -1
        for i, line in enumerate(lines[:2]):
            m = _VTT_TIME_RE.search(line)
            if m:
                match = m
                time_idx = i
                break
        if not match:
            continue
        start_srt = _vtt_ts_to_srt(*match.groups()[:4])
        end_srt = _vtt_ts_to_srt(*match.groups()[4:8])
        raw_lines = lines[time_idx + 1 :]
        cleaned_lines = []
        for ln in raw_lines:
            txt = _VTT_TAG_RE.sub("", ln).replace("&nbsp;", " ").replace("&amp;", "&").strip()
            if txt:
                cleaned_lines.append(txt)
        text = " ".join(cleaned_lines).strip()
        if not text:
            continue
        # YouTube auto-captions often repeat the previous line as a rolling 2-line cue.
        if out_cues and out_cues[-1][2] == text:
            prev_s, _prev_e, prev_t = out_cues[-1]
            out_cues[-1] = (prev_s, end_srt, prev_t)
            continue
        out_cues.append((start_srt, end_srt, text))

    parts: list[str] = []
    for idx, (s, e, t) in enumerate(out_cues, 1):
        parts.append(f"{idx}\n{s} --> {e}\n{t}")
    return "\n\n".join(parts) + ("\n" if parts else "")


def extract_heatmap_peaks(
    heatmap: Optional[Sequence[dict[str, Any]]],
    *,
    top_k: int = 12,
    min_gap_sec: float = 20.0,
) -> list[dict[str, Any]]:
    """Extract the top non-overlapping viewer replay peaks from yt-dlp's heatmap array."""
    if not heatmap:
        return []
    scored: list[dict[str, Any]] = []
    for item in heatmap:
        try:
            start = float(item.get("start_time", 0.0))
            end = float(item.get("end_time", start))
            val = float(item.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        if end > start and val > 0:
            scored.append({"start": round(start, 2), "end": round(end, 2), "score": round(val, 4)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    peaks: list[dict[str, Any]] = []
    for cand in scored:
        mid = (cand["start"] + cand["end"]) / 2.0
        if any(abs(mid - ((p["start"] + p["end"]) / 2.0)) < min_gap_sec for p in peaks):
            continue
        peaks.append(cand)
        if len(peaks) >= top_k:
            break
    peaks.sort(key=lambda x: x["start"])
    return peaks


def extract_chapters(chapters: Optional[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Normalize yt-dlp chapters into compact [{start, end, title}] dicts."""
    if not chapters:
        return []
    out: list[dict[str, Any]] = []
    for ch in chapters:
        try:
            start = round(float(ch.get("start_time", 0.0)), 2)
            end = round(float(ch.get("end_time", start)), 2)
            title = str(ch.get("title") or "").strip()
        except (TypeError, ValueError):
            continue
        if title and end >= start:
            out.append({"start": start, "end": end, "title": title})
    return out


def _pick_best_subtitle_file(raw_dir: Path, langs: Sequence[str]) -> Optional[Path]:
    """Select the best downloaded subtitle file prioritizing requested language order and SRT over VTT."""
    candidates = [p for p in sorted(raw_dir.glob("input*")) if p.suffix.lower() in (".srt", ".vtt")]
    if not candidates:
        return None

    def _rank(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        lang_rank = len(langs)
        for idx, lang in enumerate(langs):
            if f".{lang.lower()}." in name or name.endswith(f".{lang.lower()}{path.suffix.lower()}"):
                lang_rank = idx
                break
        ext_rank = 0 if path.suffix.lower() == ".srt" else 1
        return (lang_rank, ext_rank, name)

    return min(candidates, key=_rank)


def inspect_url_fast(
    url: str,
    raw_dir: Path,
    *,
    browser: Optional[str] = None,
    langs: Sequence[str] = ("en",),
) -> dict[str, Any]:
    """Pull URL metadata, manual/auto subtitles, chapters, and Most Replayed heatmap without downloading video."""
    import yt_dlp

    raw_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(raw_dir / "input.%(ext)s")
    ydl_opts: dict[str, Any] = {
        "outtmpl": outtmpl,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": list(langs),
        "subtitlesformat": "srt/vtt/best",
    }
    if browser:
        ydl_opts["cookiesfrombrowser"] = (browser,)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True) or {}

    srt_target = raw_dir / "input.srt"
    best_sub = _pick_best_subtitle_file(raw_dir, langs)
    subtitle_source: Optional[str] = None
    if best_sub is not None:
        if best_sub.suffix.lower() == ".srt":
            if best_sub.resolve() != srt_target.resolve():
                shutil.copy2(best_sub, srt_target)
            subtitle_source = "url_srt"
        else:
            converted = vtt_to_srt_text(best_sub.read_text(encoding="utf-8", errors="replace"))
            if converted.strip():
                srt_target.write_text(converted, encoding="utf-8")
                subtitle_source = "url_vtt_converted"

    duration = float(info.get("duration") or 0.0)
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    title = str(info.get("title") or "").strip()
    chapters = extract_chapters(info.get("chapters"))
    heatmap_peaks = extract_heatmap_peaks(info.get("heatmap"))

    return {
        "title": title,
        "duration_sec": round(duration, 3),
        "width": width,
        "height": height,
        "srt_path": str(srt_target) if srt_target.is_file() else None,
        "subtitle_source": subtitle_source,
        "chapters": chapters,
        "heatmap_peaks": heatmap_peaks,
    }


def download_clip_section(
    url: str,
    start_sec: float,
    end_sec: float,
    dst_path: Path,
    *,
    browser: Optional[str] = None,
    pad_sec: float = 8.0,
    max_height: Optional[int] = 720,
) -> tuple[Path, float]:
    """Download only [start_sec - pad_sec, end_sec + pad_sec] from URL via yt-dlp --download-sections.

    Returns (downloaded_file_path, actual_window_start_sec).
    """
    import sys

    win_start = max(0.0, round(start_sec - pad_sec, 2))
    win_end = round(end_sec + pad_sec, 2)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    section_spec = f"*{win_start:.2f}-{win_end:.2f}"
    fmt_primary = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]/best"
        if max_height
        else "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    )
    fmt_fallback = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best" if max_height else "bestvideo+bestaudio/best"

    last_err = ""
    for fmt in (fmt_primary, fmt_fallback):
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--quiet",
            "--no-warnings",
            "--retries",
            "3",
            "--download-sections",
            section_spec,
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            str(dst_path),
        ]
        if browser:
            cmd.extend(["--cookies-from-browser", browser])
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode == 0 and dst_path.is_file():
            return dst_path, win_start
        last_err = (res.stderr or res.stdout)[-300:]
    raise RuntimeError(f"分段下载失败 ({section_spec}): {last_err}")


def download_audio_only(
    url: str,
    dst_path: Path,
    *,
    browser: Optional[str] = None,
) -> Path:
    """Download audio-only stream for captionless URLs so local Whisper can transcribe without video."""
    import sys

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--quiet",
        "--no-warnings",
        "--retries",
        "3",
        "-f",
        "bestaudio[ext=m4a]/bestaudio/best",
        "-o",
        str(dst_path),
    ]
    if browser:
        cmd.extend(["--cookies-from-browser", browser])
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0 or not dst_path.is_file():
        raise RuntimeError(f"纯音频下载失败: {(res.stderr or res.stdout)[-300:]}")
    return dst_path
