from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .io import VideoInfo, iter_video_frames


CORE_KEYPOINTS = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
]


@dataclass
class PoseRunResult:
    keypoints_df: pd.DataFrame
    backend_name: str


class PoseEstimator(ABC):
    @abstractmethod
    def estimate(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        every_n: int = 1,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> PoseRunResult:
        raise NotImplementedError


class CSVPoseEstimator(PoseEstimator):
    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)

    def estimate(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        every_n: int = 1,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> PoseRunResult:
        df = pd.read_csv(self.csv_path)
        required = ["frame_idx", "time_s"]
        for kp in CORE_KEYPOINTS:
            required += [f"{kp}_x_px", f"{kp}_y_px", f"{kp}_conf"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Pose CSV missing columns: {missing}")
        if "processed_idx" not in df.columns:
            df["processed_idx"] = np.arange(len(df), dtype=int)
        df = df.sort_values("frame_idx").reset_index(drop=True)
        if progress_callback:
            progress_callback(1.0, "Loaded keypoints from CSV")
        return PoseRunResult(keypoints_df=df, backend_name=f"csv:{self.csv_path.name}")


class MediaPipePoseEstimator(PoseEstimator):
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError(
                "MediaPipe is not installed. Install mediapipe or provide pose_keypoints_input_csv in config."
            ) from e

        self.mp = mp
        self.pose = self.mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmark_index = {
            "nose": int(self.mp.solutions.pose.PoseLandmark.NOSE),
            "left_shoulder": int(self.mp.solutions.pose.PoseLandmark.LEFT_SHOULDER),
            "right_shoulder": int(self.mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER),
            "left_hip": int(self.mp.solutions.pose.PoseLandmark.LEFT_HIP),
            "right_hip": int(self.mp.solutions.pose.PoseLandmark.RIGHT_HIP),
            "left_wrist": int(self.mp.solutions.pose.PoseLandmark.LEFT_WRIST),
            "right_wrist": int(self.mp.solutions.pose.PoseLandmark.RIGHT_WRIST),
            "left_ankle": int(self.mp.solutions.pose.PoseLandmark.LEFT_ANKLE),
            "right_ankle": int(self.mp.solutions.pose.PoseLandmark.RIGHT_ANKLE),
        }

    def _empty_row(self, frame_idx: int, processed_idx: int, time_s: float) -> Dict[str, float]:
        row = {"frame_idx": frame_idx, "processed_idx": processed_idx, "time_s": time_s}
        for kp in CORE_KEYPOINTS:
            row[f"{kp}_x_px"] = np.nan
            row[f"{kp}_y_px"] = np.nan
            row[f"{kp}_conf"] = 0.0
        return row

    def estimate(
        self,
        video_path: str | Path,
        video_info: VideoInfo,
        every_n: int = 1,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> PoseRunResult:
        rows: List[Dict[str, float]] = []
        n_expected = max(1, video_info.total_frames // max(1, every_n))

        for i, (frame_idx, processed_idx, time_s, frame) in enumerate(
            iter_video_frames(video_path, video_info.fps, every_n=every_n)
        ):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.pose.process(rgb)

            row = self._empty_row(frame_idx, processed_idx, time_s)
            if result.pose_landmarks is not None:
                lms = result.pose_landmarks.landmark
                h, w = frame.shape[:2]
                for kp, idx in self.landmark_index.items():
                    lm = lms[idx]
                    row[f"{kp}_x_px"] = lm.x * w
                    row[f"{kp}_y_px"] = lm.y * h
                    row[f"{kp}_conf"] = float(getattr(lm, "visibility", 0.0))
            rows.append(row)

            if progress_callback and i % 20 == 0:
                progress_callback(min(0.99, (i + 1) / n_expected), "Running MediaPipe pose")

        if progress_callback:
            progress_callback(1.0, "Pose extraction complete")

        return PoseRunResult(keypoints_df=pd.DataFrame(rows), backend_name="mediapipe")


def get_pose_estimator(backend: str, pose_csv_path: str | None = None) -> PoseEstimator:
    backend = (backend or "mediapipe").lower()
    if pose_csv_path:
        return CSVPoseEstimator(pose_csv_path)
    if backend == "mediapipe":
        return MediaPipePoseEstimator()
    raise ValueError(f"Unsupported pose backend: {backend}. Available now: mediapipe or pose_keypoints_input_csv")


def interpolate_keypoints(df: pd.DataFrame, max_gap: int = 8) -> pd.DataFrame:
    out = df.copy()
    for kp in CORE_KEYPOINTS:
        for axis in ("x", "y"):
            col = f"{kp}_{axis}_px"
            conf = f"{kp}_conf"
            s = out[col].copy()
            s[out[conf] < 0.1] = np.nan
            s = s.interpolate(limit=max_gap, limit_direction="both")
            out[col] = s
    return out


def smooth_keypoints(
    df: pd.DataFrame,
    window_length: int = 11,
    polyorder: int = 2,
    ema_alpha: float = 0.35,
) -> pd.DataFrame:
    out = df.copy()
    for kp in CORE_KEYPOINTS:
        for axis in ("x", "y"):
            col = f"{kp}_{axis}_px"
            values = out[col].to_numpy(dtype=float)
            if len(values) >= window_length and np.isfinite(values).sum() >= window_length:
                filled = pd.Series(values).interpolate(limit_direction="both").to_numpy()
                smooth = savgol_filter(filled, window_length=window_length, polyorder=polyorder)
            else:
                smooth = pd.Series(values).ewm(alpha=ema_alpha, adjust=False).mean().to_numpy()
            out[f"{kp}_{axis}_px_smooth"] = smooth
    return out


def run_pose_pipeline(
    video_path: str | Path,
    video_info: VideoInfo,
    backend: str,
    pose_csv_path: str | None,
    every_n: int,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> PoseRunResult:
    estimator = get_pose_estimator(backend=backend, pose_csv_path=pose_csv_path)
    raw = estimator.estimate(
        video_path=video_path,
        video_info=video_info,
        every_n=every_n,
        progress_callback=progress_callback,
    )
    interpolated = interpolate_keypoints(raw.keypoints_df)
    smoothed = smooth_keypoints(interpolated)
    return PoseRunResult(keypoints_df=smoothed, backend_name=raw.backend_name)
