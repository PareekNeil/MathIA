from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .calibration import CalibrationTransform


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _safe_savgol(values: np.ndarray, window: int = 11, poly: int = 2) -> np.ndarray:
    v = pd.Series(values, dtype=float).interpolate(limit_direction="both").to_numpy()
    if len(v) >= window and np.isfinite(v).sum() >= window:
        return savgol_filter(v, window_length=window, polyorder=poly)
    return pd.Series(v).ewm(alpha=0.35, adjust=False).mean().to_numpy()


def _col(df: pd.DataFrame, base: str, prefer_smooth: bool = True) -> pd.Series:
    smooth_col = f"{base}_smooth"
    if prefer_smooth and smooth_col in df.columns:
        return df[smooth_col]
    return df[base]


def build_derived_signals(
    keypoints_df: pd.DataFrame,
    calibration: CalibrationTransform,
    fps: float,
    waterline_override_y_px: Optional[float] = None,
) -> pd.DataFrame:
    df = keypoints_df.copy()

    lhx = _col(df, "left_hip_x_px")
    rhx = _col(df, "right_hip_x_px")
    lhy = _col(df, "left_hip_y_px")
    rhy = _col(df, "right_hip_y_px")

    lsx = _col(df, "left_shoulder_x_px")
    rsx = _col(df, "right_shoulder_x_px")
    lsy = _col(df, "left_shoulder_y_px")
    rsy = _col(df, "right_shoulder_y_px")

    nx = _col(df, "nose_x_px")
    ny = _col(df, "nose_y_px")

    lwx = _col(df, "left_wrist_x_px")
    rwx = _col(df, "right_wrist_x_px")
    lwy = _col(df, "left_wrist_y_px")
    rwy = _col(df, "right_wrist_y_px")

    mid_hip_x = (lhx + rhx) / 2.0
    mid_hip_y = (lhy + rhy) / 2.0
    mid_shoulder_x = (lsx + rsx) / 2.0
    mid_shoulder_y = (lsy + rsy) / 2.0

    smoothed_x = _safe_savgol(mid_hip_x.to_numpy(dtype=float))
    smoothed_y = _safe_savgol(mid_hip_y.to_numpy(dtype=float))

    # Body pitch proxy from shoulders-to-hips line.
    dx = (mid_shoulder_x - mid_hip_x).to_numpy(dtype=float)
    dy = (mid_shoulder_y - mid_hip_y).to_numpy(dtype=float)
    pitch_proxy = np.degrees(np.arctan2(dy, dx))

    undulation = ny.to_numpy(dtype=float) - mid_hip_y.to_numpy(dtype=float)

    dt = 1.0 / fps if fps > 0 else 0.0
    if dt > 0:
        speed_px_per_s = np.gradient(smoothed_x, dt)
    else:
        speed_px_per_s = np.zeros_like(smoothed_x)

    X_m, Y_m = calibration.px_to_pool(smoothed_x, smoothed_y)
    if dt > 0:
        speed_m_per_s = np.gradient(X_m, dt)
    else:
        speed_m_per_s = np.zeros_like(X_m)

    wrist_y_mean = ((lwy + rwy) / 2.0).to_numpy(dtype=float)
    if dt > 0:
        wrist_motion_energy = np.abs(np.gradient(wrist_y_mean, dt))
    else:
        wrist_motion_energy = np.zeros_like(wrist_y_mean)

    waterline_y = (
        float(waterline_override_y_px)
        if waterline_override_y_px is not None
        else calibration.estimated_waterline_y_px
    )

    n = len(df)
    p_air = np.full(n, 0.33)
    p_underwater = np.full(n, 0.34)
    p_surface = np.full(n, 0.33)

    if waterline_y is not None:
        nose_depth = ny.to_numpy(dtype=float) - waterline_y
        hip_depth = smoothed_y - waterline_y

        p_underwater = _sigmoid((nose_depth - 8.0) / 12.0)
        p_air = _sigmoid((-hip_depth - 10.0) / 14.0)
        near_surface = np.exp(-np.abs(nose_depth) / 12.0)
        motion_gate = np.clip(wrist_motion_energy / (np.nanpercentile(wrist_motion_energy, 85) + 1e-6), 0, 1)
        p_surface = np.clip(near_surface * (0.3 + 0.7 * motion_gate), 0, 1)

        total = p_air + p_underwater + p_surface + 1e-8
        p_air /= total
        p_underwater /= total
        p_surface /= total

    out = pd.DataFrame(
        {
            "frame_idx": df["frame_idx"].astype(int),
            "time_s": df["time_s"].astype(float),
            "chosen_reference_points": "mid_hip+mid_shoulder",
            "mid_hip_x_px": mid_hip_x,
            "mid_hip_y_px": mid_hip_y,
            "mid_shoulder_x_px": mid_shoulder_x,
            "mid_shoulder_y_px": mid_shoulder_y,
            "smoothed_x": smoothed_x,
            "smoothed_y": smoothed_y,
            "estimated_waterline_y_px": waterline_y if waterline_y is not None else np.nan,
            "pitch_proxy": pitch_proxy,
            "undulation_amp_proxy": undulation,
            "wrist_motion_energy": wrist_motion_energy,
            "speed_px_per_s": speed_px_per_s,
            "X_m": X_m,
            "Y_m": Y_m,
            "speed_m_per_s": speed_m_per_s,
            "in_air_prob": p_air,
            "underwater_prob": p_underwater,
            "surface_prob": p_surface,
            "in_air": p_air,
            "underwater": p_underwater,
            "surface": p_surface,
        }
    )

    out["state_label"] = np.where(
        out["underwater_prob"] >= np.maximum(out["in_air_prob"], out["surface_prob"]),
        "underwater",
        np.where(out["in_air_prob"] >= out["surface_prob"], "in_air", "surface"),
    )

    return out
