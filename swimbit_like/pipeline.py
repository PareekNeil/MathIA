from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import json
import numpy as np
import pandas as pd

from .calibration import build_calibration
from .config import VideoConfig, config_to_dict, load_config, save_config
from .events import detect_events
from .io import inspect_video, read_frame
from .metrics import compute_metrics_summary
from .pose import run_pose_pipeline
from .report import generate_debug_report
from .signals import build_derived_signals
from .strokes import analyze_strokes
from .viz import create_diagnostic_plots, create_event_debug_clips, create_overlay_video


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_serializable(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_serializable(data), indent=2), encoding="utf-8")


def _video_id_from_path(video_path: str | Path) -> str:
    return Path(video_path).stem


def run_video_analysis(
    video_path: str | Path,
    config_path: str | Path,
    out_root: str | Path,
    video_id: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    render_overlays: bool = True,
) -> Dict[str, Any]:
    if progress_callback:
        progress_callback(0.01, "Loading config and video metadata")

    config: VideoConfig = load_config(config_path)
    info = inspect_video(video_path, fps_override=config.fps_override)

    vid = video_id or _video_id_from_path(video_path)
    out_dir = Path(out_root) / vid
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    save_config(out_dir / "config_used.yaml", config)

    pose_csv_input = None
    if config.pose_keypoints_input_csv:
        pose_csv_input = str((Path(config_path).parent / config.pose_keypoints_input_csv).resolve()) if not Path(config.pose_keypoints_input_csv).is_absolute() else config.pose_keypoints_input_csv

    if progress_callback:
        progress_callback(0.08, "Running pose estimation")

    pose_result = run_pose_pipeline(
        video_path=str(video_path),
        video_info=info,
        backend=config.pose_backend,
        pose_csv_path=pose_csv_input,
        every_n=config.process_every_n,
        progress_callback=(
            (lambda p, msg: progress_callback(0.08 + 0.35 * p, msg))
            if progress_callback
            else None
        ),
    )
    keypoints = pose_result.keypoints_df
    keypoints.to_csv(out_dir / "pose_keypoints.csv", index=False)

    if progress_callback:
        progress_callback(0.46, "Building calibration and derived signals")

    first_frame = read_frame(video_path, 0)
    calibration = build_calibration(config, reference_frame=first_frame)
    _write_json(out_dir / "calibration_transform.json", calibration.to_json())

    derived = build_derived_signals(
        keypoints_df=keypoints,
        calibration=calibration,
        fps=info.fps,
    )
    derived.to_csv(out_dir / "derived_signals.csv", index=False)

    if progress_callback:
        progress_callback(0.60, "Detecting events")

    events = detect_events(
        keypoints=keypoints,
        derived=derived,
        config=config,
        calibration=calibration,
        fps=info.fps,
    )
    _write_json(out_dir / "events.json", events)

    if progress_callback:
        progress_callback(0.68, "Analyzing strokes")

    strokes = analyze_strokes(
        derived=derived,
        keypoints=keypoints,
        events=events,
        config=config,
        fps=info.fps,
    )
    _write_json(out_dir / "strokes_debug.json", strokes)

    if progress_callback:
        progress_callback(0.75, "Computing phase metrics")

    metrics = compute_metrics_summary(
        video_id=vid,
        fps=info.fps,
        pool_length_m=config.pool_length_m,
        events=events,
        derived=derived,
        strokes=strokes,
        calibration=calibration,
        config=config,
    )
    pd.DataFrame([metrics]).to_csv(out_dir / "metrics_summary.csv", index=False)
    _write_json(out_dir / "metrics_summary.json", metrics)

    if progress_callback:
        progress_callback(0.80, "Generating plots and overlays")

    plot_paths = create_diagnostic_plots(
        derived=derived,
        events=events,
        strokes=strokes,
        out_dir=str(out_dir / "plots"),
    )

    if render_overlays:
        create_overlay_video(
            video_path=str(video_path),
            keypoints=keypoints,
            derived=derived,
            events=events,
            calibration=calibration,
            config=config,
            fps=info.fps,
            out_path=str(out_dir / "overlays" / "annotated_overlay.mp4"),
        )
        create_event_debug_clips(
            video_path=str(video_path),
            keypoints=keypoints,
            derived=derived,
            events=events,
            calibration=calibration,
            config=config,
            fps=info.fps,
            out_dir=str(out_dir / "overlays"),
        )

    if progress_callback:
        progress_callback(0.93, "Writing debug report")

    report_path = generate_debug_report(
        out_dir=str(out_dir),
        video_id=vid,
        video_meta={
            "video_path": str(video_path),
            "fps": info.fps,
            "total_frames": info.total_frames,
            "duration_s": info.duration_s,
            "resolution": [info.width, info.height],
            "pose_backend": pose_result.backend_name,
        },
        config_used=config_to_dict(config),
        calibration_json=calibration.to_json(),
        events=events,
        metrics_summary=metrics,
        plot_paths=plot_paths,
    )

    result = {
        "video_id": vid,
        "output_dir": str(out_dir),
        "report_path": str(report_path),
        "metrics_summary": metrics,
        "events": events,
    }

    if progress_callback:
        progress_callback(1.0, "Done")
    return result


def _find_config_for_video(configs_dir: Path, video_name: str) -> Path:
    stem = Path(video_name).stem
    options = [configs_dir / f"{stem}.yaml", configs_dir / f"{stem}.yml", configs_dir / f"{stem}.json"]
    for p in options:
        if p.exists():
            return p
    raise FileNotFoundError(f"No config found for {video_name} in {configs_dir}")


def run_batch_analysis(
    videos_dir: str | Path,
    configs_dir: str | Path,
    out_root: str | Path,
    extensions: Iterable[str] = (".mp4", ".mov", ".MP4", ".MOV"),
    render_overlays: bool = True,
) -> List[Dict[str, Any]]:
    vdir = Path(videos_dir)
    cdir = Path(configs_dir)
    videos = sorted([p for p in vdir.iterdir() if p.suffix in set(extensions)])
    results = []
    for video in videos:
        cfg = _find_config_for_video(cdir, video.name)
        res = run_video_analysis(
            video_path=video,
            config_path=cfg,
            out_root=out_root,
            video_id=video.stem,
            render_overlays=render_overlays,
        )
        results.append(res)
    return results
