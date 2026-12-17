"""Unit and regression tests for backend.services.clip_boundary_engine."""
from __future__ import annotations

import pytest

from backend.services.clip_boundary_engine import (
    AlignedWord,
    SilenceSpan,
    snap_scene_boundaries,
)
from backend.services.zero_key_pipeline import ExternalRenderPlan


def _sample_cue_487_words() -> list[AlignedWord]:
    """Simulate the Matthew McConaughey Cue 487 bleed case:
    'There will be no song. It'll all be notes.' followed 0.25s later by
    'What do you feel is the biggest mistake we make about love?'
    """
    return [
        AlignedWord("Sometimes", 2858.00, 2858.45),
        AlignedWord("it's", 2858.48, 2858.65),
        AlignedWord("just", 2858.68, 2858.90),
        AlignedWord("that.", 2858.92, 2859.25),
        AlignedWord("I", 2859.90, 2860.00),
        AlignedWord("remember", 2860.02, 2860.42),
        AlignedWord("I", 2860.45, 2860.55),
        AlignedWord("had", 2860.58, 2860.75),
        AlignedWord("an", 2860.78, 2860.90),
        AlignedWord("acting", 2860.92, 2861.30),
        AlignedWord("teacher.", 2861.32, 2861.80),
        AlignedWord("There", 2904.10, 2904.35),
        AlignedWord("will", 2904.38, 2904.55),
        AlignedWord("be", 2904.58, 2904.70),
        AlignedWord("no", 2904.72, 2904.95),
        AlignedWord("song.", 2904.98, 2905.45),
        AlignedWord("It'll", 2905.70, 2905.95),
        AlignedWord("all", 2905.98, 2906.20),
        AlignedWord("be", 2906.22, 2906.38),
        AlignedWord("notes.", 2906.40, 2906.90),
        # Next speaker's question starts 0.25s later (inside the same coarse SRT cue!)
        AlignedWord("What", 2907.15, 2907.35),
        AlignedWord("do", 2907.38, 2907.50),
        AlignedWord("you", 2907.52, 2907.68),
        AlignedWord("feel", 2907.70, 2907.98),
        AlignedWord("is", 2908.00, 2908.15),
    ]


def test_snap_prevents_next_speaker_bleed_and_matches_anchors():
    words = _sample_cue_487_words()
    audit = snap_scene_boundaries(
        words,
        original_start=2860.0,
        original_end=2909.59,
        start_text="I remember I had an acting teacher",
        end_text="It'll all be notes",
        silences=[SilenceSpan(2859.25, 2859.90)],
    )
    assert audit.start_matched is True
    assert audit.end_matched is True
    assert audit.first_words.startswith("I remember I had")
    assert audit.last_words.endswith("all be notes.")
    assert audit.excluded_prev_word == "that."
    assert audit.excluded_next_word == "What"
    # Start must be strictly after 'that.' (2859.25) and before 'I' (2859.90)
    assert 2859.25 < audit.refined_start < 2859.90
    # End must be after 'notes.' (2906.90) and strictly before 'What' (2907.15)
    assert 2906.90 < audit.refined_end < 2907.15


def test_snap_uses_safe_shot_cut_and_ignores_speech_clipping_cut():
    words = _sample_cue_487_words()
    # 2859.75 is cleanly inside the silence gap (2859.25..2859.90)
    # 2906.50 would clip 'notes.' (2906.40..2906.90) so it MUST be ignored
    # 2907.02 is cleanly inside the post-punchline gap (2906.90..2907.15)
    audit = snap_scene_boundaries(
        words,
        original_start=2860.0,
        original_end=2909.59,
        start_text="I remember I had an acting teacher",
        end_text="It'll all be notes",
        start_shot_cuts=[2859.75],
        end_shot_cuts=[2906.50, 2907.02],
    )
    assert audit.snapped_to_shot_cut_start is True
    assert audit.refined_start == pytest.approx(2859.75, abs=1e-3)
    assert audit.snapped_to_shot_cut_end is True
    assert audit.refined_end == pytest.approx(2907.02, abs=1e-3)


def test_snap_without_anchors_uses_nearest_sentence_boundaries():
    words = _sample_cue_487_words()
    audit = snap_scene_boundaries(
        words,
        original_start=2859.8,
        original_end=2907.0,
    )
    assert audit.start_matched is False
    assert audit.end_matched is False
    assert audit.first_words.startswith("I remember")
    assert audit.last_words.endswith("notes.")
    assert audit.refined_end < 2907.15


def test_external_render_plan_backward_compatible_and_accepts_anchors():
    # Legacy plan without snap_boundaries or anchors
    legacy = ExternalRenderPlan.model_validate(
        {
            "clips": [{"title": "Legacy Clip", "start": 10.0, "end": 40.0}],
            "platforms": ["youtube_shorts"],
        }
    )
    assert legacy.snap_boundaries is False
    assert legacy.clips[0].scenes[0].start_text is None

    # Upgraded plan with anchors and snap_boundaries
    upgraded = ExternalRenderPlan.model_validate(
        {
            "clips": [
                {
                    "title": "Anchored Clip",
                    "start": 10.0,
                    "end": 40.0,
                    "start_text": "I remember I had",
                    "end_text": "It'll all be notes",
                }
            ],
            "platforms": ["youtube_shorts"],
            "snap_boundaries": True,
        }
    )
    assert upgraded.snap_boundaries is True
    assert upgraded.clips[0].scenes[0].start_text == "I remember I had"
    assert upgraded.clips[0].scenes[0].end_text == "It'll all be notes"


def test_contraction_anchor_matching_handles_split_words():
    # Transcript has "It will all be notes." while anchor says "It'll all be notes"
    words = [
        AlignedWord("There", 10.0, 10.2),
        AlignedWord("will", 10.22, 10.4),
        AlignedWord("be", 10.42, 10.55),
        AlignedWord("no", 10.58, 10.75),
        AlignedWord("song.", 10.78, 11.1),
        AlignedWord("It", 11.3, 11.42),
        AlignedWord("will", 11.44, 11.62),
        AlignedWord("all", 11.65, 11.82),
        AlignedWord("be", 11.85, 11.98),
        AlignedWord("notes.", 12.0, 12.45),
        AlignedWord("Next", 12.9, 13.2),
    ]
    audit = snap_scene_boundaries(
        words,
        original_start=10.0,
        original_end=13.0,
        start_text="There'll be no song",
        end_text="It'll all be notes",
    )
    assert audit.start_matched is True
    assert audit.end_matched is True
    assert audit.last_words.endswith("notes.")
    assert audit.refined_end < 12.9


def test_build_dynamic_caption_cues_and_write_srt(tmp_path):
    from backend.services.clip_boundary_engine import build_dynamic_caption_cues, write_dynamic_srt

    words = _sample_cue_487_words()
    cues = build_dynamic_caption_cues(words, 2859.8, 2907.0, max_words_per_cue=4, max_chars=24)
    assert len(cues) >= 3
    for c in cues:
        assert len(c["words"]) <= 4
        assert c["end"] > c["start"]

    out_srt = write_dynamic_srt(cues, tmp_path / "dynamic.srt")
    assert out_srt.is_file()
    content = out_srt.read_text(encoding="utf-8")
    assert "I remember" in content
    assert "notes." in content


def test_build_dynamic_caption_cues_merges_strobe_flash_cues():
    from backend.services.clip_boundary_engine import build_dynamic_caption_cues

    # Simulate ultra-fast speech: "I don't know" (0.22s) + "if you" (0.18s) + "saw that." (0.32s)
    words = [
        AlignedWord("I", 2.10, 2.16),
        AlignedWord("don't", 2.16, 2.24),
        AlignedWord("know", 2.24, 2.32),
        AlignedWord("if", 2.32, 2.40),
        AlignedWord("you", 2.40, 2.50),
        AlignedWord("saw", 2.50, 2.66),
        AlignedWord("that.", 2.66, 2.82),
    ]
    cues = build_dynamic_caption_cues(words, 2.0, 3.0, min_cue_sec=0.42)
    # "if you" (0.18s) must be merged into "saw that." -> no sub-0.25s strobe cue!
    assert len(cues) == 2
    assert all((c["end"] - c["start"]) >= 0.21 for c in cues)
    assert "if you saw that." in cues[1]["text"]


def test_export_clean_copy_and_caption_cli_parser(tmp_path):
    from backend.cli_parts.parser import build_parser
    from backend.services.clip_boundary_engine import export_clean_copy

    src = tmp_path / "zk_raw_123.mp4"
    src.write_bytes(b"fake-mp4")
    out_dir = tmp_path / "exports"

    exported1 = export_clean_copy(src, out_dir, "Superintelligence: Is Arriving!", platform="youtube_shorts")
    exported2 = export_clean_copy(src, out_dir, "Superintelligence: Is Arriving!", platform="youtube_shorts")
    assert exported1.name == "Superintelligence_Is_Arriving_youtube_shorts.mp4"
    assert exported2.name == "Superintelligence_Is_Arriving_youtube_shorts_2.mp4"

    parser = build_parser()
    args = parser.parse_args(
        [
            "caption",
            "clip.mp4",
            "--template",
            "neon_glow_caps",
            "--loudnorm",
            "--out-dir",
            str(out_dir),
            "--whisper-model",
            "small.en",
        ]
    )
    assert args.template == "neon_glow_caps"
    assert args.loudnorm is True
    assert args.whisper_model == "small.en"
    assert args.out_dir == str(out_dir)


def test_auto_tag_power_words_and_caption_color_presets():
    from backend.services.clip_boundary_engine import auto_tag_power_words, resolve_caption_color

    cues = [
        {"start": 0.0, "end": 1.0, "text": "He posted a tweet"},
        {"start": 1.0, "end": 2.0, "text": "Superintelligence is arriving"},
        {"start": 2.0, "end": 3.0, "text": "over 30 years ago"},
        {"start": 3.0, "end": 4.0, "text": "they know each other"},
    ]
    tagged = auto_tag_power_words(cues)
    assert "*Superintelligence*" in tagged[1]["text"]
    assert "*arriving*" in tagged[1]["text"]
    assert "*30*" in tagged[2]["text"]
    assert "*years*" in tagged[2]["text"]
    # Final punchline gets a content word tagged
    assert "*" in tagged[3]["text"]

    assert resolve_caption_color("yellow") == "#FACC15"
    assert resolve_caption_color("auto", title="AI Superintelligence") == "#38BDF8"
    assert resolve_caption_color("auto", title="Two Santas Comedy") == "#EC4899"


def test_build_dynamic_caption_cues_drops_short_backchannel_flash():
    from backend.services.clip_boundary_engine import build_dynamic_caption_cues

    words = [
        AlignedWord("Become", 1.0, 1.3),
        AlignedWord("self-aware.", 1.32, 1.9),
        # Isolated 0.15s "All right." interjection surrounded by pauses
        AlignedWord("All", 2.50, 2.57),
        AlignedWord("right.", 2.58, 2.65),
        AlignedWord("You", 3.30, 3.45),
        AlignedWord("need", 3.46, 3.65),
        AlignedWord("this.", 3.66, 3.95),
    ]
    cues = build_dynamic_caption_cues(words, 0.5, 4.5, min_cue_sec=0.42)
    texts = [c["text"] for c in cues]
    assert not any("All right" in t for t in texts)
    assert len(cues) == 2
