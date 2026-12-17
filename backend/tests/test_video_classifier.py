"""Unit tests for backend.services.video_classifier."""
from __future__ import annotations

from backend.services.video_classifier import FaceBox, classify_face_observations


def test_classify_solo_talking_head():
    obs = [[FaceBox(440, 120, 220, 260)] for _ in range(5)]
    res = classify_face_observations(obs, 1280, 720, has_burned_captions=False)
    assert res["video_type"] == "solo_talking_head"
    assert res["layout_recommendation"] == "crop"
    assert res["recommended_y_pos"] == "safe"


def test_classify_two_speaker_and_multi_speaker_panel():
    two = [[FaceBox(200, 150, 180, 220), FaceBox(880, 150, 180, 220)] for _ in range(5)]
    res2 = classify_face_observations(two, 1280, 720)
    assert res2["video_type"] == "two_speaker_wide"
    assert res2["layout_recommendation"] == "split_2_panel"

    three = [[FaceBox(120, 150, 150, 190), FaceBox(560, 150, 150, 190), FaceBox(980, 150, 150, 190)] for _ in range(4)]
    res3 = classify_face_observations(three, 1280, 720)
    assert res3["video_type"] == "multi_speaker_panel"
    assert res3["layout_recommendation"] == "split_2_panel"


def test_classify_gaming_facecam_and_screen_only_with_burned_subs():
    # Small corner facecam in bottom-right of 1280x720
    corner = [[FaceBox(1050, 520, 120, 140)] for _ in range(5)]
    res_cam = classify_face_observations(corner, 1280, 720, has_burned_captions=True)
    assert res_cam["video_type"] == "screen_or_gaming_facecam"
    assert res_cam["layout_recommendation"] == "streamer_split"
    assert res_cam["recommended_y_pos"] == "mid"

    res_screen = classify_face_observations([[] for _ in range(5)], 1280, 720)
    assert res_screen["video_type"] == "screen_only"
    assert res_screen["layout_recommendation"] == "fit"
