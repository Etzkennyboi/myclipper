"""Precision clip boundary engine for AutoClip (zero-LLM, local-first).

Refines coarse SRT-based clip timestamps to millisecond-accurate speech, silence,
and camera shot-cut boundaries by running fast windowed word-level alignment
(faster-whisper on only the padded clip window), FFmpeg silence detection, and
boundary shot-cut detection.
"""
from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

_WORD_CLEAN_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff']+")
_SENTENCE_END_RE = re.compile(r"[.!?。！？]+[\"'\)\]]*$")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")
_SHOWINFO_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")

_CONTRACTIONS: dict[str, tuple[str, ...]] = {
    "it'll": ("it", "will"),
    "there'll": ("there", "will"),
    "that'll": ("that", "will"),
    "i'll": ("i", "will"),
    "you'll": ("you", "will"),
    "we'll": ("we", "will"),
    "they'll": ("they", "will"),
    "he'll": ("he", "will"),
    "she'll": ("she", "will"),
    "it's": ("it", "is"),
    "that's": ("that", "is"),
    "there's": ("there", "is"),
    "what's": ("what", "is"),
    "who's": ("who", "is"),
    "he's": ("he", "is"),
    "she's": ("she", "is"),
    "i'm": ("i", "am"),
    "you're": ("you", "are"),
    "we're": ("we", "are"),
    "they're": ("they", "are"),
    "don't": ("do", "not"),
    "doesn't": ("does", "not"),
    "didn't": ("did", "not"),
    "won't": ("will", "not"),
    "can't": ("can", "not"),
    "cannot": ("can", "not"),
    "isn't": ("is", "not"),
    "aren't": ("are", "not"),
    "wasn't": ("was", "not"),
    "weren't": ("were", "not"),
    "haven't": ("have", "not"),
    "hasn't": ("has", "not"),
    "hadn't": ("had", "not"),
    "wouldn't": ("would", "not"),
    "couldn't": ("could", "not"),
    "shouldn't": ("should", "not"),
    "i've": ("i", "have"),
    "you've": ("you", "have"),
    "we've": ("we", "have"),
    "they've": ("they", "have"),
    "i'd": ("i", "would"),
    "you'd": ("you", "would"),
    "we'd": ("we", "would"),
    "they'd": ("they", "would"),
    "let's": ("let", "us"),
}


@dataclass(frozen=True)
class AlignedWord:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True)
class SilenceSpan:
    start: float
    end: float


@dataclass
class BoundaryAudit:
    original_start: float
    original_end: float
    refined_start: float
    refined_end: float
    start_matched: bool = False
    end_matched: bool = False
    first_words: str = ""
    last_words: str = ""
    excluded_prev_word: str = ""
    excluded_next_word: str = ""
    gap_before_ms: Optional[int] = None
    gap_after_ms: Optional[int] = None
    snapped_to_shot_cut_start: bool = False
    snapped_to_shot_cut_end: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_start": round(self.original_start, 3),
            "original_end": round(self.original_end, 3),
            "refined_start": round(self.refined_start, 3),
            "refined_end": round(self.refined_end, 3),
            "delta_start_ms": int(round((self.refined_start - self.original_start) * 1000)),
            "delta_end_ms": int(round((self.refined_end - self.original_end) * 1000)),
            "duration_sec": round(self.refined_end - self.refined_start, 3),
            "start_matched": self.start_matched,
            "end_matched": self.end_matched,
            "first_words": self.first_words,
            "last_words": self.last_words,
            "excluded_prev_word": self.excluded_prev_word,
            "excluded_next_word": self.excluded_next_word,
            "gap_before_ms": self.gap_before_ms,
            "gap_after_ms": self.gap_after_ms,
            "snapped_to_shot_cut_start": self.snapped_to_shot_cut_start,
            "snapped_to_shot_cut_end": self.snapped_to_shot_cut_end,
            "warnings": list(self.warnings),
        }


def _normalize_token(text: str) -> str:
    return _WORD_CLEAN_RE.sub("", text.lower()).strip("'")


def _expand_token(raw_token: str) -> list[str]:
    norm = _normalize_token(raw_token)
    if not norm:
        return []
    if norm in _CONTRACTIONS:
        return list(_CONTRACTIONS[norm])
    return [norm.replace("'", "")]


def _tokenize_anchor(anchor: str) -> list[str]:
    out: list[str] = []
    for tok in re.split(r"\s+", anchor.strip()):
        out.extend(_expand_token(tok))
    return out


def _extract_audio_window(
    video_path: Path,
    win_start: float,
    win_end: float,
    out_wav: Path,
) -> Path:
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    dur = max(0.5, win_end - win_start)
    cmd = [
        get_ffmpeg_path(),
        "-y",
        "-ss",
        f"{max(0.0, win_start):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"FFmpeg 音频窗口提取失败: {res.stderr[-300:]}")
    return out_wav


def detect_audio_pauses(
    wav_path: Path,
    window_offset: float = 0.0,
    *,
    noise_db: float = -32.0,
    min_duration: float = 0.12,
) -> list[SilenceSpan]:
    """Detect silence/breath pauses inside an extracted WAV window via FFmpeg silencedetect."""
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    cmd = [
        get_ffmpeg_path(),
        "-i",
        str(wav_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration}",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    spans: list[SilenceSpan] = []
    pending_start: Optional[float] = None
    for line in (res.stderr or "").splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            pending_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and pending_start is not None:
            end_val = float(m_end.group(1))
            if end_val > pending_start:
                spans.append(
                    SilenceSpan(
                        start=round(window_offset + pending_start, 3),
                        end=round(window_offset + end_val, 3),
                    )
                )
            pending_start = None
    return spans


def detect_shot_cuts(
    video_path: Path,
    center_sec: float,
    *,
    radius_sec: float = 1.0,
    threshold: float = 0.28,
) -> list[float]:
    """Detect camera shot cuts within [center_sec - radius_sec, center_sec + radius_sec]."""
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    win_start = max(0.0, center_sec - radius_sec)
    dur = max(0.5, (center_sec + radius_sec) - win_start)
    cmd = [
        get_ffmpeg_path(),
        "-ss",
        f"{win_start:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-an",
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except Exception:  # noqa: BLE001
        return []
    cuts: list[float] = []
    for line in (res.stderr or "").splitlines():
        m = _SHOWINFO_PTS_RE.search(line)
        if m:
            cuts.append(round(win_start + float(m.group(1)), 3))
    return sorted(set(cuts))


def _load_local_whisper_model(model_name: str = "base"):
    """Load local faster-whisper model offline using AutoClip's runtime and model manager."""
    from backend.core.memory_guard import recommended_whisper_cpu_threads
    from backend.services import whisper_runtime
    from backend.services.whisper_model_manager import get_model_manager

    whisper_runtime.ensure_on_path()
    from faster_whisper import WhisperModel

    manager = get_model_manager()
    models_dir = str(whisper_runtime.get_models_dir() / "hub")
    cached_model = manager.get_local_model_path(model_name)
    if not cached_model:
        # Fall back to any locally installed model if `base` isn't present.
        for candidate in ("base", "small", "tiny", "medium", "large-v3"):
            found = manager.get_local_model_path(candidate)
            if found:
                cached_model = found
                model_name = candidate
                break
    return WhisperModel(
        str(cached_model) if cached_model else model_name,
        device="cpu",
        compute_type="int8",
        download_root=models_dir,
        cpu_threads=recommended_whisper_cpu_threads(),
        num_workers=1,
    )


def align_audio_window(
    wav_path: Path,
    window_offset: float,
    *,
    whisper_model: Any = None,
    language: Optional[str] = None,
) -> list[AlignedWord]:
    """Run word-level faster-whisper alignment on a short WAV window."""
    model = whisper_model or _load_local_whisper_model()
    kwargs: dict[str, Any] = {
        "word_timestamps": True,
        "vad_filter": True,
    }
    if language:
        kwargs["language"] = language
    seg_iter, _info = model.transcribe(str(wav_path), **kwargs)
    words: list[AlignedWord] = []
    for seg in seg_iter:
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            text = (getattr(w, "word", "") or "").strip()
            if not text:
                continue
            w_start = round(window_offset + float(w.start), 3)
            w_end = round(window_offset + float(w.end), 3)
            if w_end < w_start:
                w_end = w_start
            prob = float(getattr(w, "probability", 1.0) or 1.0)
            words.append(AlignedWord(word=text, start=w_start, end=w_end, probability=prob))
    return words


def _find_anchor_span(
    words: Sequence[AlignedWord],
    anchor_text: str,
    target_sec: float,
    *,
    min_index: int = 0,
    prefer_end: bool = False,
) -> Optional[tuple[int, int]]:
    """Find the word index span [i, j] best matching anchor_text near target_sec.

    Expands English contractions (e.g. "it'll" <-> "it will") on both sides while
    preserving exact source word indices.
    """
    needle = _tokenize_anchor(anchor_text)
    if not needle or not words:
        return None

    # Flatten expanded tokens while tracking each token's original word index.
    flat_tokens: list[str] = []
    flat_word_idx: list[int] = []
    for idx in range(max(0, min_index), len(words)):
        expanded = _expand_token(words[idx].word)
        for tok in expanded:
            flat_tokens.append(tok)
            flat_word_idx.append(idx)

    if not flat_tokens:
        return None

    n = len(needle)
    best_span: Optional[tuple[int, int]] = None
    best_score: float = -1.0

    for i in range(len(flat_tokens)):
        matched = 0.0
        j = i
        k = 0
        while k < n and j < min(len(flat_tokens), i + n + 2):
            ft = flat_tokens[j]
            nk = needle[k]
            if ft == nk:
                matched += 1.0
                k += 1
                j += 1
            elif ft and nk and (ft.startswith(nk) or nk.startswith(ft)) and min(len(ft), len(nk)) >= 4:
                matched += 0.85
                k += 1
                j += 1
            else:
                if matched > 0:
                    j += 1
                else:
                    break
        ratio = matched / n
        if ratio < 0.65:
            continue
        start_w = flat_word_idx[i]
        end_w = flat_word_idx[max(i, j - 1)]
        ref_time = words[end_w].end if prefer_end else words[start_w].start
        dist_penalty = abs(ref_time - target_sec) * 0.015
        score = ratio - dist_penalty
        if score > best_score:
            best_score = score
            best_span = (start_w, end_w)
    return best_span


def _nearest_sentence_start_idx(words: Sequence[AlignedWord], target_sec: float, max_shift: float = 4.0) -> int:
    candidates: list[int] = [0]
    for i in range(1, len(words)):
        prev = words[i - 1]
        gap = words[i].start - prev.end
        if _SENTENCE_END_RE.search(prev.word) or gap >= 0.35:
            candidates.append(i)
    within = [idx for idx in candidates if abs(words[idx].start - target_sec) <= max_shift]
    if within:
        return min(within, key=lambda idx: abs(words[idx].start - target_sec))
    return min(range(len(words)), key=lambda idx: abs(words[idx].start - target_sec))


def _nearest_sentence_end_idx(
    words: Sequence[AlignedWord],
    target_sec: float,
    min_index: int,
    max_shift: float = 4.0,
) -> int:
    candidates: list[int] = []
    for i in range(min_index, len(words)):
        is_last = i == len(words) - 1
        gap_next = (words[i + 1].start - words[i].end) if not is_last else 1.0
        if is_last or _SENTENCE_END_RE.search(words[i].word) or gap_next >= 0.35:
            candidates.append(i)
    within = [idx for idx in candidates if abs(words[idx].end - target_sec) <= max_shift]
    if within:
        return min(within, key=lambda idx: abs(words[idx].end - target_sec))
    return min(range(min_index, len(words)), key=lambda idx: abs(words[idx].end - target_sec))


def snap_scene_boundaries(
    words: Sequence[AlignedWord],
    original_start: float,
    original_end: float,
    *,
    start_text: Optional[str] = None,
    end_text: Optional[str] = None,
    silences: Sequence[SilenceSpan] = (),
    start_shot_cuts: Sequence[float] = (),
    end_shot_cuts: Sequence[float] = (),
    video_duration: Optional[float] = None,
    pre_pad: float = 0.12,
    post_pad: float = 0.22,
) -> BoundaryAudit:
    """Deterministically snap scene start/end to exact word, pause, and shot-cut boundaries."""
    warnings: list[str] = []
    if not words:
        warnings.append("窗口内未检测到对齐词级时间戳，保留原始边界。")
        return BoundaryAudit(
            original_start=original_start,
            original_end=original_end,
            refined_start=original_start,
            refined_end=original_end,
            warnings=warnings,
        )

    start_span = _find_anchor_span(words, start_text, original_start, prefer_end=False) if start_text else None
    if start_span is not None:
        start_idx = start_span[0]
        start_matched = True
    else:
        if start_text:
            warnings.append(f"未精确匹配起点锚点 '{start_text[:40]}'，已回退到最近句首。")
        start_idx = _nearest_sentence_start_idx(words, original_start)
        start_matched = False

    end_span = (
        _find_anchor_span(words, end_text, original_end, min_index=start_idx, prefer_end=True)
        if end_text
        else None
    )
    if end_span is not None:
        end_idx = end_span[1]
        end_matched = True
    else:
        if end_text:
            warnings.append(f"未精确匹配终点锚点 '{end_text[:40]}'，已回退到最近句尾。")
        end_idx = _nearest_sentence_end_idx(words, original_end, min_index=start_idx)
        end_matched = False

    if end_idx < start_idx:
        end_idx = start_idx

    first_word = words[start_idx]
    last_word = words[end_idx]
    prev_word = words[start_idx - 1] if start_idx > 0 else None
    next_word = words[end_idx + 1] if end_idx + 1 < len(words) else None

    # --- Compute safe start ---
    refined_start = max(0.0, first_word.start - pre_pad)
    if prev_word is not None:
        gap_before = first_word.start - prev_word.end
        if gap_before >= 0.04:
            safe_floor = prev_word.end + min(0.03, gap_before * 0.25)
            refined_start = max(refined_start, safe_floor)
        else:
            # Very tight transition: place cut at midpoint to avoid leaking previous word.
            refined_start = (prev_word.end + first_word.start) / 2.0
            warnings.append("起点与前词间隔极窄（<40ms），已在中点切分。")

    # Snap start to a silence midpoint if a silence overlaps [safe_floor, first_word.start]
    for sp in silences:
        if sp.start <= first_word.start and sp.end >= refined_start:
            silence_target = max(refined_start, min(first_word.start - 0.06, sp.end - 0.06))
            if prev_word is None or silence_target >= prev_word.end + 0.02:
                refined_start = silence_target
            break

    # Snap start to a clean camera shot cut inside the safe pre-speech gap
    snapped_shot_start = False
    shot_start_floor = (prev_word.end + 0.02) if prev_word is not None else max(0.0, first_word.start - 0.40)
    shot_start_ceil = first_word.start - 0.03
    valid_start_cuts = [
        c for c in start_shot_cuts if max(shot_start_floor, first_word.start - 0.35) <= c <= shot_start_ceil
    ]
    if valid_start_cuts:
        refined_start = max(valid_start_cuts)
        snapped_shot_start = True

    # --- Compute safe end ---
    refined_end = last_word.end + post_pad
    if video_duration and video_duration > 0:
        refined_end = min(refined_end, video_duration)

    if next_word is not None:
        gap_after = next_word.start - last_word.end
        if gap_after >= 0.06:
            safe_ceil = next_word.start - min(0.05, gap_after * 0.25)
            refined_end = min(refined_end, safe_ceil)
        else:
            refined_end = (last_word.end + next_word.start) / 2.0
            warnings.append("终点与后词间隔极窄（<60ms），已在中点截断防止串句。")

    # Snap end to a clean camera shot cut inside the safe post-speech pause
    snapped_shot_end = False
    shot_end_floor = last_word.end + 0.06
    shot_end_ceil = (next_word.start - 0.04) if next_word is not None else (last_word.end + 0.45)
    valid_end_cuts = [
        c for c in end_shot_cuts if shot_end_floor <= c <= min(shot_end_ceil, last_word.end + 0.45)
    ]
    if valid_end_cuts:
        refined_end = min(valid_end_cuts)
        snapped_shot_end = True

    if refined_end - refined_start < 0.5:
        warnings.append("对齐后片段不足 0.5 秒，已回退到原始边界。")
        refined_start, refined_end = original_start, original_end

    first_preview = " ".join(w.word for w in words[start_idx : min(len(words), start_idx + 6)])
    last_preview = " ".join(w.word for w in words[max(start_idx, end_idx - 5) : end_idx + 1])

    gap_before_ms = int(round((first_word.start - prev_word.end) * 1000)) if prev_word else None
    gap_after_ms = int(round((next_word.start - last_word.end) * 1000)) if next_word else None

    return BoundaryAudit(
        original_start=original_start,
        original_end=original_end,
        refined_start=round(refined_start, 3),
        refined_end=round(refined_end, 3),
        start_matched=start_matched,
        end_matched=end_matched,
        first_words=first_preview,
        last_words=last_preview,
        excluded_prev_word=prev_word.word if prev_word else "",
        excluded_next_word=next_word.word if next_word else "",
        gap_before_ms=gap_before_ms,
        gap_after_ms=gap_after_ms,
        snapped_to_shot_cut_start=snapped_shot_start,
        snapped_to_shot_cut_end=snapped_shot_end,
        warnings=warnings,
    )


CAPTION_COLOR_PRESETS: dict[str, str] = {
    "red": "#FF3D3D",
    "yellow": "#FACC15",
    "green": "#22C55E",
    "cyan": "#38BDF8",
    "magenta": "#EC4899",
}


def resolve_caption_color(color: Optional[str], title: str = "", caption: str = "") -> Optional[str]:
    """Resolve a color preset name or hex into a hex string, supporting 'auto' topic matching."""
    if not color:
        return None
    c = color.strip().lower()
    if c in CAPTION_COLOR_PRESETS:
        return CAPTION_COLOR_PRESETS[c]
    if c.startswith("#") and len(c) in (4, 7):
        return c
    if c == "auto":
        blob = f"{title} {caption}".lower()
        if any(k in blob for k in ("ai", "tech", "code", "model", "superintelligence", "science")):
            return CAPTION_COLOR_PRESETS["cyan"]
        if any(k in blob for k in ("money", "business", "revenue", "profit", "invest", "dollar", "million")):
            return CAPTION_COLOR_PRESETS["green"]
        if any(k in blob for k in ("funny", "comedy", "prank", "santa", "joke", "laugh")):
            return CAPTION_COLOR_PRESETS["magenta"]
        if any(k in blob for k in ("advice", "lesson", "habit", "mindset", "tip", "learn")):
            return CAPTION_COLOR_PRESETS["yellow"]
        return CAPTION_COLOR_PRESETS["red"]
    return None


_AUTO_POWER_WORDS = frozenset({
    "never", "always", "nothing", "everything", "not", "only", "secret", "real", "fake",
    "stole", "lied", "threatened", "solved", "arriving", "superintelligence", "pranked",
    "fight", "king", "father", "died", "broke", "crazy", "wrong", "right", "stop", "start",
    "million", "billion", "years", "percent", "zero", "twice", "first", "last",
    "safety", "security", "urgent", "complicated", "significant", "significance",
    "grand", "slam", "song", "notes", "power", "money", "win", "lose", "fail", "success",
})

_AUTO_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "of", "for",
    "with", "by", "is", "are", "was", "were", "be", "been", "it", "that", "this",
    "we", "you", "i", "he", "she", "they", "there", "will", "would", "could", "should",
    "just", "so", "then", "than", "as", "do", "did", "has", "have", "had", "all", "no",
})


def auto_tag_power_words(cues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Automatically tag 1-2 high-impact words with *WORD* on ~30-40% of beats."""
    if not cues:
        return cues
    tagged_beats = 0
    for idx, cue in enumerate(cues):
        text = str(cue.get("text") or "")
        if "*" in text:
            tagged_beats += 1
            continue
        tokens = text.split()
        if not tokens:
            continue
        is_final = idx == len(cues) - 1
        chosen: list[int] = []
        for t_i, tok in enumerate(tokens):
            clean = _normalize_token(tok)
            if not clean:
                continue
            if clean in _AUTO_POWER_WORDS or any(ch.isdigit() for ch in clean):
                chosen.append(t_i)
                if len(chosen) >= 2:
                    break
        # On the final punchline beat, ensure at least one strong content word is highlighted.
        if not chosen and is_final:
            best_i = max(
                range(len(tokens)),
                key=lambda j: len(_normalize_token(tokens[j])) if _normalize_token(tokens[j]) not in _AUTO_STOP_WORDS else 0,
            )
            if len(_normalize_token(tokens[best_i])) >= 4:
                chosen.append(best_i)
        if chosen:
            for j in chosen:
                tokens[j] = f"*{tokens[j]}*"
            cue["text"] = " ".join(tokens)
            tagged_beats += 1
    return cues


def build_dynamic_caption_cues(
    words: Sequence[AlignedWord],
    start_sec: float,
    end_sec: float,
    *,
    max_words_per_cue: int = 3,
    max_chars: int = 20,
    pause_break_sec: float = 0.35,
    min_cue_sec: float = 0.42,
    auto_tag: bool = True,
) -> list[dict[str, Any]]:
    """Group aligned words inside [start_sec, end_sec] into balanced 2-3 word dynamic caption cues."""
    clipped = [w for w in words if w.end > start_sec and w.start < end_sec]
    if not clipped:
        return []

    # Natural clause-starter words: prefer breaking *before* these when current group has >= 2 words
    # so phrases like "every single thing" or "will have significance" stay together.
    clause_starters = frozenset({
        "if", "when", "because", "but", "and", "or", "so", "that", "which",
        "every", "nothing", "everything", "there", "there'll", "it'll",
    })
    dangling_enders = frozenset({
        "a", "an", "the", "my", "your", "our", "their", "every", "single",
        "to", "of", "in", "on", "for", "with", "will", "be", "is", "are",
    })

    groups: list[list[AlignedWord]] = []
    cur: list[AlignedWord] = []
    cur_chars = 0

    for w in clipped:
        gap = (w.start - cur[-1].end) if cur else 0.0
        w_norm = _normalize_token(w.word)
        would_exceed_words = len(cur) >= max_words_per_cue
        would_exceed_chars = cur and (cur_chars + 1 + len(w.word) > max_chars)
        prev_ended_sentence = bool(cur and _SENTENCE_END_RE.search(cur[-1].word))
        long_pause = bool(cur and gap >= pause_break_sec)
        natural_clause_break = bool(len(cur) >= 2 and w_norm in clause_starters)

        if cur and (would_exceed_words or would_exceed_chars or prev_ended_sentence or long_pause or natural_clause_break):
            # Avoid leaving a dangling determiner/preposition at the end of a 3-word group
            if len(cur) >= 3 and _normalize_token(cur[-1].word) in dangling_enders and not prev_ended_sentence and not long_pause:
                moved = cur.pop()
                groups.append(cur)
                cur = [moved]
                cur_chars = len(moved.word)
            else:
                groups.append(cur)
                cur = []
                cur_chars = 0

        cur.append(w)
        cur_chars += len(w.word) + (1 if len(cur) > 1 else 0)

    if cur:
        groups.append(cur)

    # Rebalance isolated 1-word orphan groups into adjacent group when close in time.
    i = 0
    while i < len(groups):
        if len(groups[i]) == 1 and len(groups) > 1:
            if i > 0 and (groups[i][0].start - groups[i - 1][-1].end) < 0.35:
                if len(groups[i - 1]) >= 3:
                    groups[i].insert(0, groups[i - 1].pop())
                else:
                    groups[i - 1].append(groups[i][0])
                    groups.pop(i)
                    continue
        i += 1

    # Merge ultra-short strobe groups (< min_cue_sec) into nearest adjacent group when compact.
    if min_cue_sec > 0:
        idx = 0
        while idx < len(groups) and len(groups) > 1:
            g = groups[idx]
            dur = g[-1].end - g[0].start
            if dur < min_cue_sec:
                prev_gap = (g[0].start - groups[idx - 1][-1].end) if idx > 0 else 999.0
                next_gap = (groups[idx + 1][0].start - g[-1].end) if idx + 1 < len(groups) else 999.0
                merged = False
                # Prefer merging with the closer neighbor (within 0.25s) if combined text stays readable.
                candidates = []
                if idx > 0 and prev_gap < 0.25:
                    candidates.append((prev_gap, idx - 1, groups[idx - 1] + g))
                if idx + 1 < len(groups) and next_gap < 0.25:
                    candidates.append((next_gap, idx, g + groups[idx + 1]))
                candidates.sort(key=lambda item: item[0])
                for _gap, target_idx, combined in candidates:
                    comb_text = " ".join(w.word for w in combined)
                    if len(combined) <= 4 and len(comb_text) <= 26:
                        groups[target_idx] = combined
                        groups.pop(target_idx + 1)
                        merged = True
                        break
                if merged:
                    idx = max(0, idx - 1)
                    continue
            idx += 1

    _BACKCHANNEL_FILLERS = frozenset({
        "all right", "alright", "yeah", "yes", "right", "okay", "ok", "mm", "mhm", "uh huh", "uh-huh",
    })

    cues: list[dict[str, Any]] = []
    prev_ended_sentence = True
    for idx_g, grp in enumerate(groups):
        c_start = round(max(start_sec, grp[0].start), 3)
        c_end = round(min(end_sec, max(grp[-1].end, c_start + 0.12)), 3)
        text = " ".join(w.word for w in grp).strip()
        # Fix Whisper hyphen splits like "self -aware" -> "self-aware"
        text = re.sub(r"\s+-([A-Za-z0-9])", r"-\1", text)
        if not text or c_end <= c_start:
            continue
        dur = c_end - c_start
        norm_phrase = re.sub(r"[^a-z0-9\s-]+", "", text.lower()).strip()
        # Drop isolated ultra-short backchannel interjections (< 0.35s) so they never flash for 0.1s.
        if dur < 0.35 and norm_phrase in _BACKCHANNEL_FILLERS:
            prev_ended_sentence = True
            continue
        if prev_ended_sentence and text and text[0].islower():
            text = text[0].upper() + text[1:]
        prev_ended_sentence = bool(_SENTENCE_END_RE.search(text))
        # Otherwise extend short standalone cues up to 0.40s into trailing silence (without overlapping next cue).
        if dur < 0.40:
            next_start = groups[idx_g + 1][0].start if idx_g + 1 < len(groups) else end_sec
            c_end = round(max(c_end, min(end_sec, next_start - 0.02, c_start + 0.40)), 3)
        if c_end > c_start:
            cues.append(
                {
                    "start": c_start,
                    "end": c_end,
                    "text": text,
                    "words": [{"word": w.word, "start": w.start, "end": w.end} for w in grp],
                }
            )
    if auto_tag and cues:
        auto_tag_power_words(cues)
    return cues


def _fmt_srt_sec(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_dynamic_srt(cues: Sequence[dict[str, Any]], dst_path: Path) -> Path:
    """Write punchy dynamic cues to SRT via pysubs2 (with pure-Python fallback)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pysubs2

        subs = pysubs2.SSAFile()
        for cue in cues:
            subs.append(
                pysubs2.SSAEvent(
                    start=int(round(float(cue["start"]) * 1000)),
                    end=int(round(float(cue["end"]) * 1000)),
                    text=str(cue["text"]),
                )
            )
        subs.save(str(dst_path), format_="srt")
        return dst_path
    except Exception:  # noqa: BLE001
        lines: list[str] = []
        for idx, cue in enumerate(cues, 1):
            lines.append(f"{idx}\n{_fmt_srt_sec(float(cue['start']))} --> {_fmt_srt_sec(float(cue['end']))}\n{cue['text']}")
        dst_path.write_text("\n\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return dst_path


def detect_audio_energy_peaks(
    video_path: Path,
    *,
    window_sec: float = 10.0,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Detect high-energy speech/emphasis windows via FFmpeg astats RMS levels (local videos)."""
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    cmd = [
        get_ffmpeg_path(),
        "-i",
        str(video_path),
        "-vn",
        "-af",
        f"astats=metadata=1:reset={int(max(1, round(window_sec * 48)))},ametadata=print:key=lavfi.astats.Overall.RMS_level",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return []
    pts_re = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
    rms_re = re.compile(r"RMS_level=(-?[0-9]+(?:\.[0-9]+)?)")
    samples: list[tuple[float, float]] = []
    cur_t: Optional[float] = None
    for line in (res.stderr or "").splitlines():
        mp = pts_re.search(line)
        if mp:
            cur_t = float(mp.group(1))
            continue
        mr = rms_re.search(line)
        if mr and cur_t is not None:
            val = float(mr.group(1))
            if -80.0 < val <= 0.0:
                samples.append((cur_t, val))
    if not samples:
        return []

    # Bucket into window_sec bins and return top_k loudest windows.
    buckets: dict[int, list[float]] = {}
    for t, db in samples:
        b = int(t // window_sec)
        buckets.setdefault(b, []).append(db)
    ranked = [
        {
            "start": round(b * window_sec, 2),
            "end": round((b + 1) * window_sec, 2),
            "rms_db": round(sum(vals) / len(vals), 2),
        }
        for b, vals in buckets.items()
    ]
    ranked.sort(key=lambda x: x["rms_db"], reverse=True)
    top = ranked[:top_k]
    top.sort(key=lambda x: x["start"])
    return top


def normalize_clip_loudness(
    video_path: Path,
    *,
    target_i: float = -14.0,
    target_tp: float = -1.5,
) -> Path:
    """Normalize audio loudness to broadcast/Shorts spec (-14 LUFS) while stream-copying video."""
    import shutil
    from backend.utils.ffmpeg_utils import get_ffmpeg_path

    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在: {video_path}")
    tmp_out = video_path.with_name(f"{video_path.stem}.loudnorm{video_path.suffix}")
    cmd = [
        get_ffmpeg_path(),
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "copy",
        "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA=11",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not tmp_out.is_file():
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"音频响度标准化失败: {res.stderr[-300:]}")
    shutil.move(str(tmp_out), str(video_path))
    return video_path


def export_clean_copy(
    video_path: Path,
    out_dir: Path,
    title: str,
    *,
    platform: Optional[str] = None,
) -> Path:
    """Copy a rendered clip into out_dir with a clean human-readable filename."""
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff_-]+", "_", title.strip()).strip("_") or "clip"
    slug = slug[:80]
    suffix = f"_{platform}" if platform else ""
    dst = out_dir / f"{slug}{suffix}{video_path.suffix}"
    counter = 2
    while dst.exists():
        dst = out_dir / f"{slug}{suffix}_{counter}{video_path.suffix}"
        counter += 1
    shutil.copy2(video_path, dst)
    return dst


def verify_rendered_video(video_path: Path) -> dict[str, Any]:
    """Run automated QC checks on a rendered clip: probe streams, duration, and audio loudness."""
    from backend.utils.ffmpeg_utils import get_ffmpeg_path, get_ffprobe_path

    if not video_path.is_file():
        return {"ok": False, "error": f"视频不存在: {video_path}"}

    probe_cmd = [
        get_ffprobe_path(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    import json

    probe_res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=20)
    if probe_res.returncode != 0:
        return {"ok": False, "error": f"ffprobe 失败: {probe_res.stderr[-200:]}"}
    meta = json.loads(probe_res.stdout or "{}")
    streams = meta.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float((meta.get("format") or {}).get("duration") or 0.0)
    width = int((v_stream or {}).get("width") or 0)
    height = int((v_stream or {}).get("height") or 0)

    # Check mean / max audio volume via volumedetect
    vol_cmd = [
        get_ffmpeg_path(),
        "-i",
        str(video_path),
        "-af",
        "volumedetect",
        "-vn",
        "-f",
        "null",
        "-",
    ]
    vol_res = subprocess.run(vol_cmd, capture_output=True, text=True, timeout=30)
    mean_m = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", vol_res.stderr or "")
    max_m = re.search(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", vol_res.stderr or "")
    mean_db = float(mean_m.group(1)) if mean_m else None
    max_db = float(max_m.group(1)) if max_m else None

    warnings: list[str] = []
    if v_stream is None:
        warnings.append("缺少视频流")
    if a_stream is None:
        warnings.append("缺少音频流")
    if duration < 3.0:
        warnings.append(f"成片时长过短 ({duration:.2f}s)")
    if mean_db is not None and mean_db < -40.0:
        warnings.append(f"音频响度过低 ({mean_db} dB)")

    return {
        "ok": len(warnings) == 0,
        "video_path": str(video_path),
        "duration_sec": round(duration, 3),
        "width": width,
        "height": height,
        "has_audio": a_stream is not None,
        "mean_volume_db": mean_db,
        "max_volume_db": max_db,
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
        "warnings": warnings,
    }


def refine_scene_from_video(
    video_path: Path,
    start: float,
    end: float,
    *,
    start_text: Optional[str] = None,
    end_text: Optional[str] = None,
    video_duration: Optional[float] = None,
    window_pad: float = 8.0,
    whisper_model: Any = None,
    whisper_model_name: str = "base",
    detect_cuts: bool = True,
    align_fn: Optional[Callable[[Path, float], list[AlignedWord]]] = None,
    return_words: bool = False,
) -> Any:
    """Refine a single scene's start/end directly from the source video."""
    win_start = max(0.0, start - window_pad)
    win_end = end + window_pad
    if video_duration and video_duration > 0:
        win_end = min(video_duration, win_end)

    with tempfile.TemporaryDirectory(prefix="autoclip_align_") as tmp_dir:
        wav_path = Path(tmp_dir) / "window.wav"
        _extract_audio_window(video_path, win_start, win_end, wav_path)
        if align_fn is not None:
            words = align_fn(wav_path, win_start)
        else:
            model = whisper_model or _load_local_whisper_model(whisper_model_name)
            words = align_audio_window(wav_path, win_start, whisper_model=model)
        silences = detect_audio_pauses(wav_path, window_offset=win_start)

    start_cuts = detect_shot_cuts(video_path, start) if detect_cuts else []
    end_cuts = detect_shot_cuts(video_path, end) if detect_cuts else []

    audit = snap_scene_boundaries(
        words,
        start,
        end,
        start_text=start_text,
        end_text=end_text,
        silences=silences,
        start_shot_cuts=start_cuts,
        end_shot_cuts=end_cuts,
        video_duration=video_duration,
    )
    if return_words:
        return audit, words
    return audit


def refine_plan_data(
    video_path: Path,
    plan_data: dict[str, Any],
    *,
    video_duration: Optional[float] = None,
    detect_cuts: bool = True,
    whisper_model: Any = None,
    whisper_model_name: str = "base",
    dynamic_srt_out: Optional[Path] = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Refine every clip/scene in a plan dict and return (refined_plan, audits).

    If `dynamic_srt_out` is provided, writes punchy 2-4 word dynamic captions covering
    every refined scene so downstream rendering burns tight karaoke-paced subtitles.
    """
    import copy

    refined = copy.deepcopy(plan_data)
    clips = refined.get("clips") or []
    audits: list[dict[str, Any]] = []
    all_dynamic_cues: list[dict[str, Any]] = []

    # Load Whisper model once and reuse across all scenes in the plan.
    model = whisper_model
    if model is None and clips:
        model = _load_local_whisper_model(whisper_model_name)

    for c_idx, clip in enumerate(clips, 1):
        clip_id = clip.get("id") or f"clip_{c_idx}"
        scenes = clip.get("scenes")
        if scenes:
            for s_idx, sc in enumerate(scenes, 1):
                audit, words = refine_scene_from_video(
                    video_path,
                    float(sc["start"]),
                    float(sc["end"]),
                    start_text=sc.get("start_text"),
                    end_text=sc.get("end_text"),
                    video_duration=video_duration,
                    whisper_model=model,
                    detect_cuts=detect_cuts,
                    return_words=True,
                )
                sc["start"] = audit.refined_start
                sc["end"] = audit.refined_end
                audits.append({"clip_id": clip_id, "scene_index": s_idx, **audit.to_dict()})
                if dynamic_srt_out is not None:
                    all_dynamic_cues.extend(
                        build_dynamic_caption_cues(words, audit.refined_start, audit.refined_end)
                    )
        elif clip.get("start") is not None and clip.get("end") is not None:
            audit, words = refine_scene_from_video(
                video_path,
                float(clip["start"]),
                float(clip["end"]),
                start_text=clip.get("start_text"),
                end_text=clip.get("end_text"),
                video_duration=video_duration,
                whisper_model=model,
                detect_cuts=detect_cuts,
                return_words=True,
            )
            clip["start"] = audit.refined_start
            clip["end"] = audit.refined_end
            audits.append({"clip_id": clip_id, "scene_index": 1, **audit.to_dict()})
            if dynamic_srt_out is not None:
                all_dynamic_cues.extend(
                    build_dynamic_caption_cues(words, audit.refined_start, audit.refined_end)
                )

    if dynamic_srt_out is not None and all_dynamic_cues:
        all_dynamic_cues.sort(key=lambda c: c["start"])
        write_dynamic_srt(all_dynamic_cues, dynamic_srt_out)

    return refined, audits
