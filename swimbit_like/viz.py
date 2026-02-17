from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration import CalibrationTransform
from .config import VideoConfig
from .pose import CORE_KEYPOINTS


SKELETON_EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_wrist"),
    ("right_shoulder", "right_wrist"),
    ("left_hip", "left_ankle"),
    ("right_hip", "right_ankle"),
]


def _frame_lookup(df: pd.DataFrame) -> Dict[int, pd.Series]:
    return {int(r["frame_idx"]): r for _, r in df.iterrows()}


def _phase_label(frame_idx: int, events: Dict[str, Dict[str, Any]], includes_turn: bool) -> str:
    e = events.get("entry", {}).get("frame_idx")
    b1 = events.get("breakout1", {}).get("frame_idx")
    t = events.get("touch50", {}).get("frame_idx")
    p = events.get("pushoff", {}).get("frame_idx")
    b2 = events.get("breakout2", {}).get("frame_idx")
    f = events.get("finish", {}).get("frame_idx")

    if e is None:
        return "UNKNOWN"
    if frame_idx < e:
        return "AIR"
    if frame_idx < (b1 or 10**9):
        return "UW1"

    if not includes_turn:
        if f is not None and frame_idx < f:
            return "S1"
        return "POST"

    if t is not None and frame_idx < t:
        return "S1"
    if p is not None and frame_idx < p:
        return "TURN"
    if b2 is not None and frame_idx < b2:
        return "UW2"
    if f is not None and frame_idx < f:
        return "S2"
    return "POST"


def _draw_event_labels(frame: np.ndarray, frame_idx: int, events: Dict[str, Dict[str, Any]]) -> None:
    y = 30
    for name, data in events.items():
        idx = data.get("frame_idx")
        if idx is None:
            continue
        if abs(frame_idx - int(idx)) <= 1:
            cv2.putText(frame, f"EVENT: {name}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y += 24


def _draw_static_lines(frame: np.ndarray, calibration: CalibrationTransform) -> None:
    if calibration.wall_line_points and len(calibration.wall_line_points) >= 2:
        p0 = tuple(int(v) for v in calibration.wall_line_points[0])
        p1 = tuple(int(v) for v in calibration.wall_line_points[1])
        cv2.line(frame, p0, p1, (0, 255, 255), 2)
        cv2.putText(frame, "wall", (p0[0] + 4, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    if calibration.marker15_line_points and len(calibration.marker15_line_points) >= 2:
        p0 = tuple(int(v) for v in calibration.marker15_line_points[0])
        p1 = tuple(int(v) for v in calibration.marker15_line_points[1])
        cv2.line(frame, p0, p1, (255, 255, 0), 2)
        cv2.putText(frame, "15m", (p0[0] + 4, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    if calibration.estimated_waterline_y_px is not None:
        y = int(calibration.estimated_waterline_y_px)
        cv2.line(frame, (0, y), (frame.shape[1] - 1, y), (255, 0, 0), 2)
        cv2.putText(frame, "waterline", (8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)


def _draw_pose(frame: np.ndarray, row: pd.Series) -> None:
    pts = {}
    for kp in CORE_KEYPOINTS:
        x = row.get(f"{kp}_x_px_smooth", np.nan)
        y = row.get(f"{kp}_y_px_smooth", np.nan)
        c = row.get(f"{kp}_conf", 0.0)
        if np.isfinite(x) and np.isfinite(y) and c >= 0.05:
            p = (int(x), int(y))
            pts[kp] = p
            cv2.circle(frame, p, 4, (0, 255, 0), -1)
            cv2.putText(frame, kp, (p[0] + 4, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 0), 1)

    for a, b in SKELETON_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (120, 220, 120), 2)


def _annotate_frame(
    frame: np.ndarray,
    frame_idx: int,
    key_row: Optional[pd.Series],
    sig_row: Optional[pd.Series],
    events: Dict[str, Dict[str, Any]],
    calibration: CalibrationTransform,
    includes_turn: bool,
) -> np.ndarray:
    out = frame.copy()
    _draw_static_lines(out, calibration)

    if key_row is not None:
        _draw_pose(out, key_row)

    if sig_row is not None:
        speed = sig_row.get("speed_m_per_s", np.nan)
        state = sig_row.get("state_label", "unknown")
        cv2.putText(out, f"speed={speed:.2f} m/s", (15, out.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        cv2.putText(out, f"state={state}", (15, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)

    phase = _phase_label(frame_idx, events, includes_turn=includes_turn)
    cv2.putText(out, f"phase={phase}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(out, f"frame={frame_idx}", (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    _draw_event_labels(out, frame_idx, events)
    return out


def create_overlay_video(
    video_path: str,
    keypoints: pd.DataFrame,
    derived: pd.DataFrame,
    events: Dict[str, Dict[str, Any]],
    calibration: CalibrationTransform,
    config: VideoConfig,
    fps: float,
    out_path: str,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    key_lookup = _frame_lookup(keypoints)
    sig_lookup = _frame_lookup(derived)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        key_row = key_lookup.get(frame_idx)
        sig_row = sig_lookup.get(frame_idx)
        annotated = _annotate_frame(
            frame,
            frame_idx,
            key_row,
            sig_row,
            events,
            calibration,
            includes_turn=config.includes_turn,
        )
        writer.write(annotated)
        frame_idx += 1

    writer.release()
    cap.release()


def create_event_debug_clips(
    video_path: str,
    keypoints: pd.DataFrame,
    derived: pd.DataFrame,
    events: Dict[str, Dict[str, Any]],
    calibration: CalibrationTransform,
    config: VideoConfig,
    fps: float,
    out_dir: str,
    window_s: float = 2.0,
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    key_lookup = _frame_lookup(keypoints)
    sig_lookup = _frame_lookup(derived)

    for event_name, ev in events.items():
        idx = ev.get("frame_idx")
        if idx is None:
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        half = int((window_s * fps) / 2)
        start = max(0, int(idx) - half)
        end = min(total_frames - 1, int(idx) + half)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        writer = cv2.VideoWriter(
            str(out_path / f"event_{event_name}.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if fps > 0 else 30.0,
            (width, height),
        )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame_i = start
        event_still_saved = False
        while frame_i <= end:
            ok, frame = cap.read()
            if not ok:
                break
            key_row = key_lookup.get(frame_i)
            sig_row = sig_lookup.get(frame_i)
            annotated = _annotate_frame(
                frame,
                frame_i,
                key_row,
                sig_row,
                events,
                calibration,
                includes_turn=config.includes_turn,
            )
            writer.write(annotated)

            if not event_still_saved and frame_i == int(idx):
                cv2.imwrite(str(out_path / f"event_{event_name}.png"), annotated)
                event_still_saved = True

            frame_i += 1

        writer.release()
        cap.release()


def create_diagnostic_plots(
    derived: pd.DataFrame,
    events: Dict[str, Dict[str, Any]],
    strokes: Dict[str, Any],
    out_dir: str,
) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}

    # Main trajectory/speed plot.
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    t = derived["time_s"].to_numpy(dtype=float)
    axes[0].plot(t, derived["X_m"], label="X_m")
    axes[0].set_ylabel("X")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, derived["smoothed_y"], label="smoothed_y (px)", color="tab:orange")
    axes[1].plot(t, derived["estimated_waterline_y_px"], label="waterline (px)", color="tab:blue", alpha=0.7)
    axes[1].set_ylabel("Y (px)")
    axes[1].legend(loc="upper right")

    axes[2].plot(t, derived["speed_m_per_s"], label="speed_m_per_s", color="tab:green")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Speed (m/s)")
    axes[2].legend(loc="upper right")

    for name, ev in events.items():
        ts = ev.get("time_s")
        if ts is None:
            continue
        for ax in axes:
            ax.axvline(ts, linestyle="--", alpha=0.4)
        axes[0].text(ts, axes[0].get_ylim()[1], name, rotation=90, fontsize=8, va="top")

    fig.tight_layout()
    main_plot = out / "signals_overview.png"
    fig.savefig(main_plot, dpi=140)
    plt.close(fig)
    paths["signals_overview"] = str(main_plot)

    # Stroke plots per segment.
    for seg_name in ["S1", "S2"]:
        seg = strokes.get(seg_name, {})
        diag = seg.get("diagnostics", {})
        if not diag:
            continue

        time_s = np.asarray(diag.get("time_s", []), dtype=float)
        raw = np.asarray(diag.get("raw_signal", []), dtype=float)
        filt = np.asarray(diag.get("filtered_signal", []), dtype=float)
        peak_idx = np.asarray(diag.get("peak_local_idx", []), dtype=int)

        if len(time_s) == 0:
            continue

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(time_s, raw, label=f"{seg.get('signal_name', 'signal')} raw", alpha=0.5)
        ax.plot(time_s, filt, label="filtered", linewidth=2)
        if len(peak_idx) > 0:
            peak_idx = peak_idx[(peak_idx >= 0) & (peak_idx < len(time_s))]
            ax.scatter(time_s[peak_idx], filt[peak_idx], color="red", zorder=5, label="detected peaks")
        ax.set_title(f"Stroke signal diagnostics - {seg_name}")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Signal")
        ax.legend(loc="upper right")
        fig.tight_layout()

        p = out / f"stroke_{seg_name}.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths[f"stroke_{seg_name}"] = str(p)

        # Cycle duration histogram.
        durs = seg.get("cycle_durations_s", [])
        if durs:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.hist(durs, bins=min(12, max(5, len(durs))), color="tab:purple", alpha=0.7)
            ax.set_title(f"Cycle duration histogram - {seg_name}")
            ax.set_xlabel("Duration (s)")
            ax.set_ylabel("Count")
            fig.tight_layout()
            hp = out / f"stroke_{seg_name}_hist.png"
            fig.savefig(hp, dpi=140)
            plt.close(fig)
            paths[f"stroke_{seg_name}_hist"] = str(hp)

    return paths
