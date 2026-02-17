from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

from .config import VideoConfig


@dataclass
class SegmentStrokeResult:
    start_frame: Optional[int]
    end_frame: Optional[int]
    duration_s: float
    cycles: int
    sr_hz: float
    signal_name: str
    peak_frames: List[int]
    cycle_durations_s: List[float]
    params_used: Dict[str, Any]
    diagnostics: Dict[str, Any]


def _bandpass(signal: np.ndarray, fps: float, min_hz: float, max_hz: float) -> np.ndarray:
    if fps <= 0 or len(signal) < 12:
        return signal - np.nanmean(signal)
    nyq = 0.5 * fps
    lo = max(0.01, min_hz / nyq)
    hi = min(0.99, max_hz / nyq)
    if lo >= hi:
        return signal - np.nanmean(signal)
    b, a = butter(2, [lo, hi], btype="band")
    filled = pd.Series(signal, dtype=float).interpolate(limit_direction="both").to_numpy()
    try:
        return filtfilt(b, a, filled)
    except ValueError:
        return filled - np.nanmean(filled)


def _periodicity_score(signal: np.ndarray, fps: float, min_hz: float, max_hz: float) -> float:
    if len(signal) < 8 or fps <= 0:
        return 0.0
    centered = signal - np.nanmean(signal)
    if np.nanstd(centered) < 1e-6:
        return 0.0
    spectrum = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fps)
    power = np.abs(spectrum) ** 2
    band = (freqs >= min_hz) & (freqs <= max_hz)
    if not np.any(band):
        return 0.0
    band_power = np.sum(power[band])
    total_power = np.sum(power) + 1e-9
    return float(band_power / total_power)


def _choose_signal(
    derived_slice: pd.DataFrame,
    keypoints_slice: pd.DataFrame,
    fps: float,
    min_hz: float,
    max_hz: float,
) -> Tuple[str, np.ndarray, Dict[str, float]]:
    signals = {
        "mid_hip_y": derived_slice["smoothed_y"].to_numpy(dtype=float),
        "pitch_proxy": derived_slice["pitch_proxy"].to_numpy(dtype=float),
        "undulation_amp_proxy": derived_slice["undulation_amp_proxy"].to_numpy(dtype=float),
        "wrist_recovery_proxy": ((
            keypoints_slice["left_wrist_y_px_smooth"].to_numpy(dtype=float)
            + keypoints_slice["right_wrist_y_px_smooth"].to_numpy(dtype=float)
        ) / 2.0),
    }

    scores = {}
    for name, sig in signals.items():
        filt = _bandpass(sig, fps=fps, min_hz=min_hz, max_hz=max_hz)
        scores[name] = _periodicity_score(filt, fps=fps, min_hz=min_hz, max_hz=max_hz)

    best_name = max(scores, key=scores.get)
    return best_name, signals[best_name], scores


def _analyze_segment(
    derived: pd.DataFrame,
    keypoints: pd.DataFrame,
    start_frame: Optional[int],
    end_frame: Optional[int],
    fps: float,
    params: Dict[str, Any],
) -> SegmentStrokeResult:
    if start_frame is None or end_frame is None or end_frame <= start_frame:
        return SegmentStrokeResult(
            start_frame=start_frame,
            end_frame=end_frame,
            duration_s=0.0,
            cycles=0,
            sr_hz=0.0,
            signal_name="none",
            peak_frames=[],
            cycle_durations_s=[],
            params_used=params,
            diagnostics={},
        )

    seg = derived[(derived["frame_idx"] >= start_frame) & (derived["frame_idx"] <= end_frame)].copy()
    seg_kp = keypoints[(keypoints["frame_idx"] >= start_frame) & (keypoints["frame_idx"] <= end_frame)].copy()
    if len(seg) < 4 or len(seg_kp) < 4:
        return SegmentStrokeResult(
            start_frame=start_frame,
            end_frame=end_frame,
            duration_s=0.0,
            cycles=0,
            sr_hz=0.0,
            signal_name="insufficient_data",
            peak_frames=[],
            cycle_durations_s=[],
            params_used=params,
            diagnostics={},
        )

    min_hz = float(params.get("min_hz", 0.4))
    max_hz = float(params.get("max_hz", 1.2))
    prom = float(params.get("min_peak_prominence", 4.0))
    min_peak_distance_s = float(params.get("min_peak_distance_s", 0.45))

    chosen_name, raw_signal, score_map = _choose_signal(seg, seg_kp, fps=fps, min_hz=min_hz, max_hz=max_hz)
    filtered = _bandpass(raw_signal, fps=fps, min_hz=min_hz, max_hz=max_hz)

    min_distance = max(1, int(min_peak_distance_s * fps))
    peaks, props = find_peaks(filtered, prominence=prom, distance=min_distance)
    if len(peaks) < 2:
        troughs, trough_props = find_peaks(-filtered, prominence=prom, distance=min_distance)
        if len(troughs) > len(peaks):
            peaks = troughs
            props = trough_props

    peak_frames = seg.iloc[peaks]["frame_idx"].astype(int).tolist() if len(peaks) > 0 else []
    cycle_durations = (np.diff(peaks) / fps).tolist() if len(peaks) > 1 and fps > 0 else []

    duration_s = float(seg["time_s"].iloc[-1] - seg["time_s"].iloc[0])
    cycles = int(len(peaks))
    sr_hz = float(cycles / duration_s) if duration_s > 0 else 0.0

    return SegmentStrokeResult(
        start_frame=int(start_frame),
        end_frame=int(end_frame),
        duration_s=duration_s,
        cycles=cycles,
        sr_hz=sr_hz,
        signal_name=chosen_name,
        peak_frames=peak_frames,
        cycle_durations_s=[float(x) for x in cycle_durations],
        params_used={
            "min_hz": min_hz,
            "max_hz": max_hz,
            "min_peak_prominence": prom,
            "min_peak_distance_s": min_peak_distance_s,
        },
        diagnostics={
            "time_s": seg["time_s"].tolist(),
            "raw_signal": [float(v) for v in raw_signal],
            "filtered_signal": [float(v) for v in filtered],
            "peak_local_idx": [int(x) for x in peaks.tolist()],
            "peak_prominence": [float(v) for v in props.get("prominences", [])],
            "signal_scores": {k: float(v) for k, v in score_map.items()},
        },
    )


def analyze_strokes(
    derived: pd.DataFrame,
    keypoints: pd.DataFrame,
    events: Dict[str, Dict[str, Any]],
    config: VideoConfig,
    fps: float,
) -> Dict[str, Any]:
    params = config.stroke_params

    b1 = events.get("breakout1", {}).get("frame_idx")
    touch = events.get("touch50", {}).get("frame_idx")
    b2 = events.get("breakout2", {}).get("frame_idx")
    finish = events.get("finish", {}).get("frame_idx")

    s1_end = touch if config.includes_turn else finish
    s1 = _analyze_segment(derived, keypoints, b1, s1_end, fps=fps, params=params)

    if config.includes_turn:
        s2 = _analyze_segment(derived, keypoints, b2, finish, fps=fps, params=params)
    else:
        s2 = SegmentStrokeResult(
            start_frame=None,
            end_frame=None,
            duration_s=0.0,
            cycles=0,
            sr_hz=0.0,
            signal_name="not_applicable",
            peak_frames=[],
            cycle_durations_s=[],
            params_used=params,
            diagnostics={},
        )

    return {
        "S1": {
            "start_frame": s1.start_frame,
            "end_frame": s1.end_frame,
            "duration_s": s1.duration_s,
            "cycles": s1.cycles,
            "sr_hz": s1.sr_hz,
            "signal_name": s1.signal_name,
            "peak_frames": s1.peak_frames,
            "cycle_durations_s": s1.cycle_durations_s,
            "params_used": s1.params_used,
            "diagnostics": s1.diagnostics,
        },
        "S2": {
            "start_frame": s2.start_frame,
            "end_frame": s2.end_frame,
            "duration_s": s2.duration_s,
            "cycles": s2.cycles,
            "sr_hz": s2.sr_hz,
            "signal_name": s2.signal_name,
            "peak_frames": s2.peak_frames,
            "cycle_durations_s": s2.cycle_durations_s,
            "params_used": s2.params_used,
            "diagnostics": s2.diagnostics,
        },
    }
