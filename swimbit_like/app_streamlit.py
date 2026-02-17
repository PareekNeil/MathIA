from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict

import cv2
import numpy as np
import streamlit as st
import yaml

try:
    from .pipeline import run_video_analysis
except ImportError:
    # Streamlit executes this file as a script, not as a package module.
    from swimbit_like.pipeline import run_video_analysis


DEFAULT_CONFIG = {
    "pool_length_m": 50,
    "camera_view": "side",
    "includes_start": True,
    "includes_turn": True,
    "includes_finish": True,
    "process_every_n": 1,
    "pose_backend": "mediapipe",
    "known_markers": {
        "wall_line_points": None,
        "marker15_line_points": None,
        "waterline_points": None,
    },
    "calibration": {
        "mode": "A",
        "homography_points_px": None,
        "axis_points_px": None,
        "known_distance_points_px": None,
        "known_distance_m": None,
    },
    "manual_events": {},
}


def _load_frame(video_path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def _video_info(video_path: str) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {"fps": fps, "frames": frames, "width": w, "height": h}


def _parse_points(text: str):
    text = text.strip()
    if not text:
        return None
    return json.loads(text)


def app() -> None:
    st.set_page_config(page_title="Swim Analysis", layout="wide")
    st.title("Butterfly Video Analysis (Explainable)")

    if "temp_dir" not in st.session_state:
        st.session_state.temp_dir = TemporaryDirectory()

    work_dir = Path(st.session_state.temp_dir.name)
    out_root = work_dir / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)

    st.subheader("1) Input Video")
    upload = st.file_uploader("Upload video (.mp4/.mov)", type=["mp4", "mov"])
    video_path_text = st.text_input("Or use local video path", value="")

    video_path = None
    if upload is not None:
        target = work_dir / upload.name
        target.write_bytes(upload.read())
        video_path = str(target)
    elif video_path_text.strip():
        video_path = video_path_text.strip()

    if not video_path:
        st.info("Upload a video or set a local path to continue.")
        return

    try:
        info = _video_info(video_path)
        st.write(f"FPS: {info['fps']:.2f}, frames: {info['frames']}, size: {info['width']}x{info['height']}")
    except Exception as e:
        st.error(str(e))
        return

    st.subheader("2) Config and Calibration")
    cfg_text = st.text_area(
        "Config YAML",
        value=yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False),
        height=380,
    )

    try:
        cfg = yaml.safe_load(cfg_text) or {}
    except Exception as e:
        st.error(f"Invalid YAML: {e}")
        return

    frame_idx = st.slider("Calibration frame", min_value=0, max_value=max(0, info["frames"] - 1), value=min(5, max(0, info["frames"] - 1)))
    frame = _load_frame(video_path, frame_idx)
    st.image(frame, caption=f"Frame {frame_idx}", use_container_width=True)

    st.markdown("Enter clicked points as JSON arrays of `[x,y]`.")
    wall_pts = st.text_input("wall_line_points (2 points)", value=json.dumps(cfg.get("known_markers", {}).get("wall_line_points") or []))
    marker15_pts = st.text_input("marker15_line_points (2 points, optional)", value=json.dumps(cfg.get("known_markers", {}).get("marker15_line_points") or []))
    waterline_pts = st.text_input("waterline_points (2 points, optional)", value=json.dumps(cfg.get("known_markers", {}).get("waterline_points") or []))
    homography_pts = st.text_input("homography_points_px (4 points for Mode A)", value=json.dumps(cfg.get("calibration", {}).get("homography_points_px") or []))

    col_l, col_r = st.columns(2)
    with col_l:
        cal_mode = st.selectbox("Calibration mode", options=["A", "B", "C"], index=["A", "B", "C"].index(str(cfg.get("calibration", {}).get("mode", "A"))))
        axis_pts = st.text_input("axis_points_px (2 points for Mode B)", value=json.dumps(cfg.get("calibration", {}).get("axis_points_px") or []))
    with col_r:
        known_dist_pts = st.text_input("known_distance_points_px (2 points for Mode B)", value=json.dumps(cfg.get("calibration", {}).get("known_distance_points_px") or []))
        known_dist_m = st.number_input("known_distance_m", min_value=0.0, value=float(cfg.get("calibration", {}).get("known_distance_m") or 0.0), step=0.5)

    if st.button("Save Config"):
        cfg.setdefault("known_markers", {})
        cfg.setdefault("calibration", {})
        cfg["known_markers"]["wall_line_points"] = _parse_points(wall_pts)
        cfg["known_markers"]["marker15_line_points"] = _parse_points(marker15_pts)
        cfg["known_markers"]["waterline_points"] = _parse_points(waterline_pts)

        cfg["calibration"]["mode"] = cal_mode
        cfg["calibration"]["homography_points_px"] = _parse_points(homography_pts)
        cfg["calibration"]["axis_points_px"] = _parse_points(axis_pts)
        cfg["calibration"]["known_distance_points_px"] = _parse_points(known_dist_pts)
        cfg["calibration"]["known_distance_m"] = float(known_dist_m) if known_dist_m > 0 else None

        cfg_path = work_dir / "streamlit_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        st.session_state.config_path = str(cfg_path)
        st.success(f"Saved config: {cfg_path}")

    st.subheader("3) Run Analysis")
    if "config_path" not in st.session_state:
        cfg_path = work_dir / "streamlit_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        st.session_state.config_path = str(cfg_path)

    run_clicked = st.button("Run Analysis")
    if run_clicked:
        bar = st.progress(0)
        status = st.empty()

        def progress(p: float, msg: str):
            bar.progress(int(max(0, min(100, round(p * 100)))))
            status.write(msg)

        result = run_video_analysis(
            video_path=video_path,
            config_path=st.session_state.config_path,
            out_root=str(out_root),
            progress_callback=progress,
            render_overlays=True,
        )
        st.session_state.last_result = result
        st.success("Analysis complete")

    if "last_result" not in st.session_state:
        return

    result = st.session_state.last_result
    out_dir = Path(result["output_dir"])

    st.subheader("4) Summary")
    st.json(result["metrics_summary"])

    overlay_path = out_dir / "overlays" / "annotated_overlay.mp4"
    if overlay_path.exists():
        st.video(str(overlay_path))

    st.markdown(f"Debug report: `{out_dir / 'debug_report.html'}`")

    st.subheader("5) Event Corrections")
    events_path = out_dir / "events.json"
    events = json.loads(events_path.read_text(encoding="utf-8"))
    correction_cfg = yaml.safe_load(Path(st.session_state.config_path).read_text(encoding="utf-8")) or {}
    correction_cfg.setdefault("manual_events", {})

    for ev_name, ev in events.items():
        if ev.get("frame_idx") is None:
            continue
        default_idx = int(ev["frame_idx"])
        new_idx = st.number_input(
            f"{ev_name} frame",
            min_value=0,
            max_value=max(0, info["frames"] - 1),
            value=default_idx,
            step=1,
            key=f"corr_{ev_name}",
        )
        reason = st.text_input(f"{ev_name} correction reason", value="manual review", key=f"reason_{ev_name}")
        if new_idx != default_idx:
            correction_cfg["manual_events"][ev_name] = {"frame_idx": int(new_idx), "reason": reason}

    if st.button("Apply Corrections and Re-run"):
        # Re-run using previously extracted keypoints for speed.
        correction_cfg["pose_keypoints_input_csv"] = str(out_dir / "pose_keypoints.csv")
        cfg_path = work_dir / "streamlit_config_corrected.yaml"
        cfg_path.write_text(yaml.safe_dump(correction_cfg, sort_keys=False), encoding="utf-8")
        st.session_state.config_path = str(cfg_path)

        bar = st.progress(0)
        status = st.empty()

        def progress2(p: float, msg: str):
            bar.progress(int(max(0, min(100, round(p * 100)))))
            status.write(msg)

        result = run_video_analysis(
            video_path=video_path,
            config_path=st.session_state.config_path,
            out_root=str(out_root),
            progress_callback=progress2,
            render_overlays=True,
        )
        st.session_state.last_result = result
        st.success("Re-run complete with manual event overrides")


if __name__ == "__main__":
    app()
