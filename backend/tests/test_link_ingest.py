"""Unit tests for backend.services.link_ingest (Fast Link-First Engine)."""
from __future__ import annotations

from backend.services.link_ingest import (
    _pick_best_subtitle_file,
    extract_chapters,
    extract_heatmap_peaks,
    vtt_to_srt_text,
)


def test_vtt_to_srt_text_deduplicates_and_strips_tags():
    vtt = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.200 align:start position:0%
<c>Hello</c> world

00:00:03.200 --> 00:00:05.000
Hello world

00:00:05.100 --> 00:00:08.450
This is &amp; a test.
"""
    srt = vtt_to_srt_text(vtt)
    assert "WEBVTT" not in srt
    assert "<c>" not in srt
    assert "00:00:01,000 --> 00:00:05,000\nHello world" in srt
    assert "00:00:05,100 --> 00:00:08,450\nThis is & a test." in srt


def test_extract_heatmap_peaks_ranks_and_dedupes_by_gap():
    heatmap = [
        {"start_time": 0.0, "end_time": 10.0, "value": 0.2},
        {"start_time": 100.0, "end_time": 110.0, "value": 0.95},
        {"start_time": 105.0, "end_time": 115.0, "value": 0.90},  # within min_gap_sec of 100..110
        {"start_time": 300.0, "end_time": 310.0, "value": 0.85},
    ]
    peaks = extract_heatmap_peaks(heatmap, top_k=5, min_gap_sec=20.0)
    assert len(peaks) == 3
    assert [p["start"] for p in peaks] == [0.0, 100.0, 300.0]
    assert peaks[1]["score"] == 0.95


def test_extract_chapters_and_subtitle_picker(tmp_path):
    chapters = extract_chapters([{"start_time": 0, "end_time": 60, "title": "Intro"}])
    assert chapters == [{"start": 0.0, "end": 60.0, "title": "Intro"}]

    (tmp_path / "input.zh.vtt").write_text("WEBVTT", encoding="utf-8")
    (tmp_path / "input.en.vtt").write_text("WEBVTT", encoding="utf-8")
    (tmp_path / "input.en.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")

    picked = _pick_best_subtitle_file(tmp_path, ("en", "zh"))
    assert picked is not None
    assert picked.name == "input.en.srt"
