"""Fast 1-2s Video X-Ray Classifier for AutoClip.

Samples ~10-12 frames across a video/section and uses OpenCV YuNet face detection
plus pre-burned subtitle detection to classify the video layout:
- solo_talking_head
- two_speaker_wide
- multi_speaker_panel (3+ faces)
- screen_or_gaming_facecam (small corner face + screen/content)
- screen_only (0 faces)
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceBox:
    x: float
    y: float
    w: float
    h: float


def classify_face_observations(
    frame_faces: Sequence[Sequence[FaceBox]],
    frame_w: int,
    frame_h: int,
    *,
    has_burned_captions: bool = False,
) -> dict[str, Any]:
    """Deterministically classify video type & layout from sampled frame face boxes."""
    if not frame_faces or frame_w <= 0 or frame_h <= 0:
        return {
            "video_type": "screen_only",
            "layout_recommendation": "fit",
            "has_burned_captions": has_burned_captions,
            "recommended_y_pos": "mid" if has_burned_captions else "safe",
            "avg_faces": 0.0,
            "max_faces": 0,
        }

    counts = [len(f) for f in frame_faces]
    avg_faces = round(sum(counts) / len(counts), 2)
    max_faces = max(counts)
    frame_area = float(frame_w * frame_h)

    # Check if faces are small & tucked in a corner (gaming / reaction facecam)
    corner_small = 0
    total_boxes = 0
    for boxes in frame_faces:
        for b in boxes:
            total_boxes += 1
            area_ratio = (b.w * b.h) / frame_area
            cx = (b.x + b.w / 2.0) / frame_w
            cy = (b.y + b.h / 2.0) / frame_h
            in_corner = (cx < 0.25 or cx > 0.75) and (cy < 0.30 or cy > 0.70)
            if area_ratio < 0.035 and in_corner:
                corner_small += 1

    if max_faces == 0:
        vtype = "screen_only"
        layout = "fit"
    elif total_boxes > 0 and (corner_small / total_boxes) >= 0.6 and avg_faces <= 1.3:
        vtype = "screen_or_gaming_facecam"
        layout = "streamer_split"
    elif avg_faces >= 2.3 or max_faces >= 3:
        vtype = "multi_speaker_panel"
        layout = "split_2_panel"
    elif avg_faces >= 1.4 or max_faces == 2:
        vtype = "two_speaker_wide"
        layout = "split_2_panel"
    else:
        vtype = "solo_talking_head"
        layout = "crop"

    return {
        "video_type": vtype,
        "layout_recommendation": layout,
        "has_burned_captions": has_burned_captions,
        "recommended_y_pos": "mid" if has_burned_captions else "safe",
        "avg_faces": avg_faces,
        "max_faces": max_faces,
    }


def classify_video_xray(
    video_path: Path,
    *,
    sample_count: int = 10,
) -> dict[str, Any]:
    """Run a fast 1-2s X-Ray on a video file to detect speaker layout & burned captions."""
    import cv2
    from backend.services.studio import burned_subtitles, framing
    from backend.utils.ffmpeg_utils import get_ffprobe_path

    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return classify_face_observations([], 0, 0, has_burned_captions=False)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0

    detector = framing.create_detector(cv2, w, h) if (w > 0 and h > 0 and hasattr(framing, "create_detector")) else None
    observations: list[list[FaceBox]] = []

    step = max(1, total_frames // max(1, sample_count))
    for i in range(sample_count):
        frame_idx = min(max(0, total_frames - 1), i * step + step // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, img = cap.read()
        if not ok or img is None:
            continue
        boxes: list[FaceBox] = []
        if detector is not None:
            try:
                detector.setInputSize((w, h))
                _, faces = detector.detect(img)
                if faces is not None:
                    for row in faces:
                        if float(row[14]) >= 0.55:
                            boxes.append(FaceBox(float(row[0]), float(row[1]), float(row[2]), float(row[3])))
            except Exception:  # noqa: BLE001
                pass
        observations.append(boxes)
    cap.release()

    has_burned = False
    if duration > 0:
        try:
            has_burned = bool(burned_subtitles.has_burned_subtitles(video_path, duration))
        except Exception:  # noqa: BLE001
            has_burned = False

    result = classify_face_observations(observations, w, h, has_burned_captions=has_burned)
    result["width"] = w
    result["height"] = h
    result["duration_sec"] = round(duration, 2)
    result["sampled_frames"] = len(observations)
    return result
