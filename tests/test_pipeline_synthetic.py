from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from swimbit_like.pipeline import run_video_analysis


def _piecewise_x_m(i: int) -> float:
    if i < 15:
        return 0.0 + 0.05 * i
    if i < 45:
        return 0.75 + (i - 15) * (11.25 / 30.0)  # UW1
    if i < 120:
        return 12.0 + (i - 45) * (38.0 / 75.0)  # S1 to touch
    if i < 130:
        return 50.0 - (i - 120) * 0.1  # turn
    if i < 150:
        return 49.0 - (i - 130) * (14.0 / 20.0)  # UW2
    if i < 220:
        return 35.0 - (i - 150) * (35.0 / 70.0)  # S2 to finish
    return 0.0


def _phase(i: int) -> str:
    if i < 15:
        return "air"
    if i < 45:
        return "uw1"
    if i < 120:
        return "s1"
    if i < 130:
        return "turn"
    if i < 150:
        return "uw2"
    if i < 220:
        return "s2"
    return "finish"


def _make_synthetic_fixture(tmp_path: Path):
    fps = 30.0
    n = 240
    w, h = 960, 540
    waterline_y = 220

    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    rows = []
    x0 = 120.0
    px_per_m = 12.0

    for i in range(n):
        t = i / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (30, 30, 30)
        cv2.line(frame, (0, waterline_y), (w - 1, waterline_y), (160, 120, 80), 2)
        cv2.line(frame, (int(x0), 60), (int(x0), h - 30), (70, 160, 240), 2)
        cv2.line(frame, (int(x0 + 50 * px_per_m), 60), (int(x0 + 50 * px_per_m), h - 30), (70, 160, 240), 2)

        ph = _phase(i)
        x_m = _piecewise_x_m(i)
        x_px = x0 + x_m * px_per_m

        if ph in {"air"}:
            hip_y = 180
            shoulder_y = 150
            nose_y = 130
        elif ph in {"uw1", "uw2", "turn"}:
            hip_y = 250
            shoulder_y = 225
            nose_y = 215
        elif ph in {"s1", "s2"}:
            hip_y = 195 + 10 * np.sin(2 * np.pi * t * 0.85)
            shoulder_y = hip_y - 28
            nose_y = shoulder_y - 18
        else:
            hip_y = 193
            shoulder_y = 165
            nose_y = 145

        wrist_osc = 0.0
        if ph in {"s1", "s2"}:
            wrist_osc = 25 * np.sin(2 * np.pi * t * 0.9)

        kp = {
            "nose": (x_px + 3, nose_y),
            "left_shoulder": (x_px - 20, shoulder_y),
            "right_shoulder": (x_px + 20, shoulder_y),
            "left_hip": (x_px - 16, hip_y),
            "right_hip": (x_px + 16, hip_y),
            "left_wrist": (x_px - 40, shoulder_y + 18 + wrist_osc),
            "right_wrist": (x_px + 40, shoulder_y + 18 - wrist_osc),
            "left_ankle": (x_px - 12, hip_y + 38),
            "right_ankle": (x_px + 12, hip_y + 38),
        }

        for p in kp.values():
            cv2.circle(frame, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)

        writer.write(frame)

        conf = 0.95
        if 15 <= i <= 18:
            conf = 0.15

        row = {"frame_idx": i, "processed_idx": i, "time_s": t}
        for name, (x, y) in kp.items():
            row[f"{name}_x_px"] = float(x)
            row[f"{name}_y_px"] = float(y)
            row[f"{name}_conf"] = conf
        rows.append(row)

    writer.release()

    pose_csv = tmp_path / "synthetic_pose.csv"
    pd.DataFrame(rows).to_csv(pose_csv, index=False)

    config = {
        "pool_length_m": 50,
        "camera_view": "side",
        "includes_start": True,
        "includes_turn": True,
        "includes_finish": True,
        "process_every_n": 1,
        "pose_backend": "mediapipe",
        "pose_keypoints_input_csv": str(pose_csv),
        "known_markers": {
            "wall_line_points": [[x0, 60], [x0, h - 30]],
            "marker15_line_points": [[x0 + 15 * px_per_m, 60], [x0 + 15 * px_per_m, h - 30]],
            "waterline_points": [[0, waterline_y], [w - 1, waterline_y]],
        },
        "calibration": {
            "mode": "B",
            "axis_points_px": [[x0, 300], [x0 + 50 * px_per_m, 300]],
            "known_distance_points_px": [[x0, 300], [x0 + 50 * px_per_m, 300]],
            "known_distance_m": 50,
        },
        "thresholds": {
            "breakout_wrist_energy_threshold": 1.5,
            "breakout_sustain_frames": 4,
            "entry_min_duration_frames": 2,
            "low_confidence": 0.3,
            "wall_contact_tol_m": 1.5,
            "ankle_push_speed_threshold_mps": 0.2,
        },
        "stroke_params": {
            "min_hz": 0.45,
            "max_hz": 1.2,
            "min_peak_prominence": 2.0,
            "min_peak_distance_s": 0.45,
        },
    }

    cfg_path = tmp_path / "synthetic_config.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    return video_path, cfg_path


def test_pipeline_outputs_exist(tmp_path: Path):
    video_path, cfg_path = _make_synthetic_fixture(tmp_path)
    out_root = tmp_path / "outputs"

    result = run_video_analysis(
        video_path=video_path,
        config_path=cfg_path,
        out_root=out_root,
        render_overlays=False,
    )

    out_dir = Path(result["output_dir"])
    required = [
        out_dir / "config_used.yaml",
        out_dir / "pose_keypoints.csv",
        out_dir / "derived_signals.csv",
        out_dir / "calibration_transform.json",
        out_dir / "events.json",
        out_dir / "metrics_summary.json",
        out_dir / "metrics_summary.csv",
        out_dir / "strokes_debug.json",
        out_dir / "plots" / "signals_overview.png",
        out_dir / "debug_report.html",
    ]
    for path in required:
        assert path.exists(), f"Missing output file: {path}"


def test_event_ordering_and_non_negative_durations(tmp_path: Path):
    video_path, cfg_path = _make_synthetic_fixture(tmp_path)
    out_root = tmp_path / "outputs"

    result = run_video_analysis(
        video_path=video_path,
        config_path=cfg_path,
        out_root=out_root,
        render_overlays=False,
    )

    out_dir = Path(result["output_dir"])
    events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))

    ordered = [
        events["entry"]["frame_idx"],
        events["breakout1"]["frame_idx"],
        events["touch50"]["frame_idx"],
        events["pushoff"]["frame_idx"],
        events["breakout2"]["frame_idx"],
        events["finish"]["frame_idx"],
    ]
    assert all(a is not None and b is not None and b >= a for a, b in zip(ordered[:-1], ordered[1:]))

    for key in ["T_air", "T_UW1", "T_S1", "T_turn", "T_UW2", "T_S2", "T_total"]:
        val = metrics.get(key)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            assert val >= 0, f"Expected non-negative {key}, got {val}"
