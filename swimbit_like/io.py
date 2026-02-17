from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Tuple

import cv2


@dataclass
class VideoInfo:
    path: Path
    fps: float
    total_frames: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        if self.fps <= 0:
            return 0.0
        return self.total_frames / self.fps


FrameRecord = Tuple[int, int, float, any]


def inspect_video(video_path: str | Path, fps_override: float | None = None) -> VideoInfo:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps_override and fps_override > 0:
        fps = float(fps_override)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if fps <= 0:
        fps = 30.0

    return VideoInfo(path=path, fps=fps, total_frames=total_frames, width=width, height=height)


def iter_video_frames(
    video_path: str | Path,
    fps: float,
    every_n: int = 1,
) -> Generator[FrameRecord, None, None]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    every_n = max(1, int(every_n))
    original_idx = 0
    processed_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if original_idx % every_n == 0:
            time_s = original_idx / fps if fps > 0 else 0.0
            yield original_idx, processed_idx, time_s, frame
            processed_idx += 1
        original_idx += 1

    cap.release()


def read_frame(video_path: str | Path, frame_idx: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame
