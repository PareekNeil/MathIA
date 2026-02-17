from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .calibration import CalibrationTransform
from .config import VideoConfig


@dataclass
class EventCandidate:
    frame_idx: int
    confidence: float
    method: str
    supporting_signals: Dict[str, Any]
    thresholds: Dict[str, Any]


def _run_start(cond: np.ndarray, sustain: int = 1, start_at: int = 0) -> Optional[int]:
    n = len(cond)
    i = max(0, start_at)
    while i < n:
        if cond[i]:
            j = i
            while j < n and cond[j]:
                j += 1
            if j - i >= sustain:
                return i
            i = j
        i += 1
    return None


def _first_crossing(values: np.ndarray, threshold: float, direction: str, start_at: int = 0) -> Optional[int]:
    if len(values) < 2:
        return None
    start_at = max(1, start_at)
    if direction == "up":
        idx = np.where((values[start_at - 1 : -1] < threshold) & (values[start_at:] >= threshold))[0]
    else:
        idx = np.where((values[start_at - 1 : -1] > threshold) & (values[start_at:] <= threshold))[0]
    if len(idx) == 0:
        return None
    return int(start_at + idx[0])


def _closest_by_methods(candidates: List[EventCandidate], max_spread: int = 20) -> float:
    if len(candidates) <= 1:
        return candidates[0].confidence if candidates else 0.0
    idxs = np.array([c.frame_idx for c in candidates], dtype=float)
    spread = float(np.nanmax(idxs) - np.nanmin(idxs))
    agreement = float(np.clip(1.0 - spread / max_spread, 0.0, 1.0))
    base = float(np.mean([c.confidence for c in candidates]))
    return float(np.clip(0.65 * base + 0.35 * agreement, 0.0, 1.0))


def _pick_event(
    name: str,
    candidates: List[EventCandidate],
    fallback_idx: int,
    times: np.ndarray,
    frames: np.ndarray,
) -> Dict[str, Any]:
    if not candidates:
        idx = int(np.clip(fallback_idx, 0, len(times) - 1))
        return {
            "time_s": float(times[idx]),
            "frame_idx": int(frames[idx]),
            "confidence": 0.2,
            "method_used": "fallback",
            "supporting_signals": {},
            "thresholds_used": {},
            "alternatives": [],
        }

    best = max(candidates, key=lambda c: c.confidence)
    fused_conf = _closest_by_methods(candidates)
    return {
        "time_s": float(times[best.frame_idx]),
        "frame_idx": int(frames[best.frame_idx]),
        "confidence": float(np.clip(fused_conf, 0.0, 1.0)),
        "method_used": best.method,
        "supporting_signals": best.supporting_signals,
        "thresholds_used": best.thresholds,
        "alternatives": [
            {
                "method": c.method,
                "frame_idx": int(frames[c.frame_idx]),
                "time_s": float(times[c.frame_idx]),
                "confidence": c.confidence,
            }
            for c in candidates
        ],
    }


def _get_mid_shoulder_y(derived: pd.DataFrame) -> np.ndarray:
    return derived["mid_shoulder_y_px"].to_numpy(dtype=float)


def _get_torso_conf(keypoints: pd.DataFrame) -> np.ndarray:
    cols = [
        "left_shoulder_conf",
        "right_shoulder_conf",
        "left_hip_conf",
        "right_hip_conf",
    ]
    return keypoints[cols].mean(axis=1).to_numpy(dtype=float)


def detect_events(
    keypoints: pd.DataFrame,
    derived: pd.DataFrame,
    config: VideoConfig,
    calibration: CalibrationTransform,
    fps: float,
) -> Dict[str, Dict[str, Any]]:
    times = derived["time_s"].to_numpy(dtype=float)
    frames = derived["frame_idx"].to_numpy(dtype=int)
    n = len(derived)

    waterline = calibration.estimated_waterline_y_px
    mid_hip_y = derived["smoothed_y"].to_numpy(dtype=float)
    shoulder_y = _get_mid_shoulder_y(derived)
    nose_y = keypoints["nose_y_px_smooth"].to_numpy(dtype=float)
    wrist_energy = derived["wrist_motion_energy"].to_numpy(dtype=float)
    surface_prob = derived["surface_prob"].to_numpy(dtype=float)
    uw_prob = derived["underwater_prob"].to_numpy(dtype=float)
    speed_m = derived["speed_m_per_s"].to_numpy(dtype=float)
    speed_px = derived["speed_px_per_s"].to_numpy(dtype=float)
    X_m = derived["X_m"].to_numpy(dtype=float)

    thresholds = config.thresholds

    events: Dict[str, Dict[str, Any]] = {}

    # ENTRY -----------------------------------------------------------------
    entry_candidates: List[EventCandidate] = []
    if config.includes_start:
        if waterline is not None:
            idx = _first_crossing(mid_hip_y, waterline, direction="up")
            if idx is not None:
                sustain = int(thresholds["entry_min_duration_frames"])
                if idx + sustain < n:
                    underwater_ratio = float(np.mean(mid_hip_y[idx : idx + sustain] > waterline))
                else:
                    underwater_ratio = 0.0
                entry_candidates.append(
                    EventCandidate(
                        frame_idx=idx,
                        confidence=float(np.clip(0.45 + 0.45 * underwater_ratio, 0.0, 1.0)),
                        method="mid_hip_crosses_waterline",
                        supporting_signals={
                            "mid_hip_y": float(mid_hip_y[idx]),
                            "waterline_y": float(waterline),
                            "underwater_ratio_next_frames": underwater_ratio,
                        },
                        thresholds={"entry_min_duration_frames": sustain},
                    )
                )

        torso_conf = _get_torso_conf(keypoints)
        motion = np.abs(np.gradient(mid_hip_y)) * fps
        low_conf = torso_conf < thresholds["low_confidence"]
        high_motion = motion > np.nanpercentile(motion, 80)
        idx = _run_start(low_conf & high_motion, sustain=2, start_at=1)
        if idx is not None:
            entry_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=0.55,
                    method="splash_like_motion_plus_keypoint_loss",
                    supporting_signals={
                        "torso_conf": float(torso_conf[idx]),
                        "motion_energy": float(motion[idx]),
                    },
                    thresholds={
                        "low_confidence": thresholds["low_confidence"],
                        "motion_percentile": 80,
                    },
                )
            )

    entry = _pick_event("entry", entry_candidates, fallback_idx=0, times=times, frames=frames)
    events["entry"] = entry

    # BREAKOUT 1 ------------------------------------------------------------
    b1_candidates: List[EventCandidate] = []
    start_after = int(np.searchsorted(frames, entry["frame_idx"] + 1, side="left"))

    sustain_n = int(thresholds["breakout_sustain_frames"])
    wrist_thr = float(thresholds["breakout_wrist_energy_threshold"])

    if waterline is not None:
        cond = (nose_y < waterline - 2.0) & (shoulder_y < waterline + 3.0)
        idx = _run_start(cond, sustain=sustain_n, start_at=start_after)
        if idx is not None:
            b1_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=0.72,
                    method="head_above_waterline",
                    supporting_signals={
                        "nose_y": float(nose_y[idx]),
                        "shoulder_y": float(shoulder_y[idx]),
                        "waterline_y": float(waterline),
                    },
                    thresholds={"breakout_sustain_frames": sustain_n},
                )
            )

    cond_stroke = (surface_prob > uw_prob) & (wrist_energy > wrist_thr)
    idx = _run_start(cond_stroke, sustain=max(3, sustain_n // 2), start_at=start_after)
    if idx is not None:
        b1_candidates.append(
            EventCandidate(
                frame_idx=idx,
                confidence=0.65,
                method="sustained_surface_stroking",
                supporting_signals={
                    "surface_prob": float(surface_prob[idx]),
                    "underwater_prob": float(uw_prob[idx]),
                    "wrist_motion_energy": float(wrist_energy[idx]),
                },
                thresholds={"wrist_energy_threshold": wrist_thr},
            )
        )

    b1 = _pick_event(
        "breakout1",
        b1_candidates,
        fallback_idx=min(n - 1, start_after + int(1.0 * fps)),
        times=times,
        frames=frames,
    )
    events["breakout1"] = b1

    # TOUCH (first wall) ----------------------------------------------------
    touch_candidates: List[EventCandidate] = []
    target_wall = config.pool_length_m
    b1_row = int(np.searchsorted(frames, b1["frame_idx"], side="left"))

    if calibration.has_metric_scale():
        dist = np.abs(X_m - target_wall)
        idx = int(np.argmin(dist[max(0, b1_row) :])) + max(0, b1_row)
        tol = float(thresholds["wall_contact_tol_m"])
        conf = float(np.clip(1.0 - dist[idx] / (tol + 1e-6), 0.2, 0.95))
        touch_candidates.append(
            EventCandidate(
                frame_idx=idx,
                confidence=conf,
                method="wrist_or_body_reaches_wall_plane_m",
                supporting_signals={"X_m": float(X_m[idx]), "target_wall_m": float(target_wall), "dist_to_wall_m": float(dist[idx])},
                thresholds={"wall_contact_tol_m": tol},
            )
        )

    # Motion-based fallback (works without calibration).
    speed_abs = np.abs(speed_m) if calibration.has_metric_scale() else np.abs(speed_px)
    decel = -np.gradient(speed_abs)
    idx_candidates = np.where((decel > np.nanpercentile(decel, 90)) & (np.arange(n) > b1_row))[0]
    if len(idx_candidates) > 0:
        idx = int(idx_candidates[0])
        touch_candidates.append(
            EventCandidate(
                frame_idx=idx,
                confidence=0.52,
                method="sudden_deceleration_near_wall_proxy",
                supporting_signals={"deceleration_proxy": float(decel[idx]), "speed_proxy": float(speed_abs[idx])},
                thresholds={"deceleration_percentile": 90},
            )
        )

    touch_default = min(n - 1, b1_row + int(6.0 * fps))
    touch = _pick_event("touch50", touch_candidates, fallback_idx=touch_default, times=times, frames=frames)
    if not config.includes_turn:
        touch = {
            "time_s": None,
            "frame_idx": None,
            "confidence": None,
            "method_used": "not_applicable",
            "supporting_signals": {},
            "thresholds_used": {},
            "alternatives": [],
        }
    events["touch50"] = touch

    # PUSH-OFF ---------------------------------------------------------------
    if config.includes_turn and touch["frame_idx"] is not None:
        push_candidates: List[EventCandidate] = []
        touch_row = int(np.searchsorted(frames, touch["frame_idx"], side="left"))
        start = touch_row + 1

        if calibration.has_metric_scale():
            dist_to_wall = np.abs(X_m - target_wall)
            speed_up = np.gradient(dist_to_wall)
            cond = (speed_up > thresholds["ankle_push_speed_threshold_mps"] / max(1, fps)) & (np.abs(speed_m) > 0.3)
            idx = _run_start(cond, sustain=2, start_at=start)
            if idx is not None:
                push_candidates.append(
                    EventCandidate(
                        frame_idx=idx,
                        confidence=0.75,
                        method="distance_from_wall_increases_with_velocity",
                        supporting_signals={
                            "dist_to_wall_m": float(dist_to_wall[idx]),
                            "dist_rate": float(speed_up[idx]),
                            "speed_m_per_s": float(speed_m[idx]),
                        },
                        thresholds={"ankle_push_speed_threshold_mps": thresholds["ankle_push_speed_threshold_mps"]},
                    )
                )

        speed_proxy = np.abs(speed_px)
        accel_proxy = np.gradient(speed_proxy)
        idx = _run_start(accel_proxy > np.nanpercentile(accel_proxy, 85), sustain=2, start_at=start)
        if idx is not None:
            push_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=0.55,
                    method="acceleration_after_touch_proxy",
                    supporting_signals={"accel_proxy": float(accel_proxy[idx]), "speed_proxy": float(speed_proxy[idx])},
                    thresholds={"acceleration_percentile": 85},
                )
            )

        push = _pick_event(
            "pushoff",
            push_candidates,
            fallback_idx=min(n - 1, start + int(0.6 * fps)),
            times=times,
            frames=frames,
        )
    else:
        push = {
            "time_s": None,
            "frame_idx": None,
            "confidence": None,
            "method_used": "not_applicable",
            "supporting_signals": {},
            "thresholds_used": {},
            "alternatives": [],
        }
    events["pushoff"] = push

    # BREAKOUT 2 -------------------------------------------------------------
    if config.includes_turn and push["frame_idx"] is not None:
        b2_candidates: List[EventCandidate] = []
        push_row = int(np.searchsorted(frames, push["frame_idx"], side="left"))
        start2 = push_row + 1

        if waterline is not None:
            cond = (nose_y < waterline - 2.0) & (shoulder_y < waterline + 3.0)
            idx = _run_start(cond, sustain=sustain_n, start_at=start2)
            if idx is not None:
                b2_candidates.append(
                    EventCandidate(
                        frame_idx=idx,
                        confidence=0.7,
                        method="head_above_waterline",
                        supporting_signals={
                            "nose_y": float(nose_y[idx]),
                            "shoulder_y": float(shoulder_y[idx]),
                            "waterline_y": float(waterline),
                        },
                        thresholds={"breakout_sustain_frames": sustain_n},
                    )
                )

        cond_stroke2 = (surface_prob > uw_prob) & (wrist_energy > wrist_thr)
        idx = _run_start(cond_stroke2, sustain=max(3, sustain_n // 2), start_at=start2)
        if idx is not None:
            b2_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=0.62,
                    method="sustained_surface_stroking",
                    supporting_signals={
                        "surface_prob": float(surface_prob[idx]),
                        "underwater_prob": float(uw_prob[idx]),
                        "wrist_motion_energy": float(wrist_energy[idx]),
                    },
                    thresholds={"wrist_energy_threshold": wrist_thr},
                )
            )

        b2 = _pick_event(
            "breakout2",
            b2_candidates,
            fallback_idx=min(n - 1, start2 + int(1.0 * fps)),
            times=times,
            frames=frames,
        )
    else:
        b2 = {
            "time_s": None,
            "frame_idx": None,
            "confidence": None,
            "method_used": "not_applicable",
            "supporting_signals": {},
            "thresholds_used": {},
            "alternatives": [],
        }
    events["breakout2"] = b2

    # FINISH -----------------------------------------------------------------
    finish_candidates: List[EventCandidate] = []
    if config.includes_finish:
        start_finish = (
            int(np.searchsorted(frames, b2["frame_idx"], side="left")) + 1
            if b2["frame_idx"] is not None
            else int(np.searchsorted(frames, b1["frame_idx"], side="left")) + 1
        )
        start_finish = max(0, start_finish)

        if calibration.has_metric_scale():
            # If turn exists, finish likely at opposite wall (x=0). If no turn, at x=pool_length.
            finish_target = 0.0 if config.includes_turn else config.pool_length_m
            dist = np.abs(X_m - finish_target)
            idx = int(np.argmin(dist[start_finish:])) + start_finish
            conf = float(np.clip(1.0 - dist[idx] / (thresholds["wall_contact_tol_m"] + 1e-6), 0.25, 0.95))
            finish_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=conf,
                    method="body_reaches_finish_wall_plane_m",
                    supporting_signals={
                        "X_m": float(X_m[idx]),
                        "finish_target_wall_m": float(finish_target),
                        "dist_to_finish_wall_m": float(dist[idx]),
                    },
                    thresholds={"wall_contact_tol_m": thresholds["wall_contact_tol_m"]},
                )
            )

        decel_finish = -np.gradient(np.abs(speed_m) if calibration.has_metric_scale() else np.abs(speed_px))
        idx_candidates = np.where((decel_finish > np.nanpercentile(decel_finish, 90)) & (np.arange(n) >= start_finish))[0]
        if len(idx_candidates) > 0:
            idx = int(idx_candidates[-1])
            finish_candidates.append(
                EventCandidate(
                    frame_idx=idx,
                    confidence=0.58,
                    method="terminal_deceleration_proxy",
                    supporting_signals={"deceleration_proxy": float(decel_finish[idx])},
                    thresholds={"deceleration_percentile": 90},
                )
            )

        finish_default = n - 1
        finish = _pick_event("finish", finish_candidates, fallback_idx=finish_default, times=times, frames=frames)
    else:
        finish = {
            "time_s": None,
            "frame_idx": None,
            "confidence": None,
            "method_used": "not_applicable",
            "supporting_signals": {},
            "thresholds_used": {},
            "alternatives": [],
        }
    events["finish"] = finish

    _apply_manual_overrides(events, config.manual_events, times, frames)
    return events


def _apply_manual_overrides(
    events: Dict[str, Dict[str, Any]],
    manual_events: Dict[str, Dict[str, Any]],
    times: np.ndarray,
    frames: np.ndarray,
) -> None:
    if not manual_events:
        return
    for event_name, override in manual_events.items():
        if event_name not in events:
            continue
        if events[event_name].get("method_used") == "not_applicable":
            continue

        original = {
            "time_s": events[event_name].get("time_s"),
            "frame_idx": events[event_name].get("frame_idx"),
            "confidence": events[event_name].get("confidence"),
            "method_used": events[event_name].get("method_used"),
        }

        new_idx = override.get("frame_idx")
        new_time = override.get("time_s")

        row_idx = None
        if new_idx is None and new_time is not None:
            row_idx = int(np.argmin(np.abs(times - float(new_time))))
        elif new_idx is not None:
            # External/manual frame index may not be sampled; map to nearest processed frame.
            row_idx = int(np.argmin(np.abs(frames - int(new_idx))))

        if row_idx is None:
            continue

        row_idx = int(np.clip(row_idx, 0, len(times) - 1))
        new_frame = int(frames[row_idx])
        new_time = float(times[row_idx])

        events[event_name].update(
            {
                "time_s": new_time,
                "frame_idx": new_frame,
                "confidence": 1.0,
                "method_used": "manual_override",
                "manual_correction": {
                    "reason": override.get("reason", "user corrected in config"),
                    "original": original,
                },
            }
        )
