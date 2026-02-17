from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import yaml


DEFAULT_THRESHOLDS = {
    "low_confidence": 0.35,
    "entry_min_duration_frames": 3,
    "breakout_sustain_frames": 6,
    "breakout_wrist_energy_threshold": 7.5,
    "wall_contact_tol_m": 0.75,
    "wall_contact_tol_px": 30,
    "touch_extension_threshold_px": 35,
    "ankle_push_speed_threshold_mps": 0.7,
    "ankle_push_speed_threshold_pxps": 40,
}

DEFAULT_STROKE_PARAMS = {
    "min_hz": 0.4,
    "max_hz": 1.2,
    "min_peak_prominence": 4.0,
    "min_peak_distance_s": 0.45,
}


@dataclass
class KnownMarkers:
    wall_line_points: Optional[List[List[float]]] = None
    marker15_line_points: Optional[List[List[float]]] = None
    flags5m_points: Optional[List[List[float]]] = None
    waterline_points: Optional[List[List[float]]] = None


@dataclass
class CalibrationConfig:
    mode: str = "A"
    homography_points_px: Optional[List[List[float]]] = None
    axis_points_px: Optional[List[List[float]]] = None
    known_distance_points_px: Optional[List[List[float]]] = None
    known_distance_m: Optional[float] = None
    lane_width_m: float = 2.5


@dataclass
class VideoConfig:
    pool_length_m: float = 50.0
    lane_number: Optional[int] = None
    known_markers: KnownMarkers = field(default_factory=KnownMarkers)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    camera_view: str = "side"
    fps_override: Optional[float] = None
    includes_start: bool = True
    includes_turn: bool = True
    includes_finish: bool = True
    process_every_n: int = 1
    pose_backend: str = "mediapipe"
    pose_keypoints_input_csv: Optional[str] = None
    manual_events: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    thresholds: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    stroke_params: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STROKE_PARAMS))


def _deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_raw(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() in {".yaml", ".yml"}:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise ValueError("Config must be yaml/yml/json")
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping")
    return data


def load_config(path: str | Path) -> VideoConfig:
    raw = _load_raw(path)

    base = asdict(VideoConfig())
    merged = _deep_merge(base, raw)

    # Ensure nested defaults are merged with user overrides.
    merged["thresholds"] = _deep_merge(DEFAULT_THRESHOLDS, merged.get("thresholds", {}))
    merged["stroke_params"] = _deep_merge(DEFAULT_STROKE_PARAMS, merged.get("stroke_params", {}))

    known_markers = KnownMarkers(**(merged.get("known_markers") or {}))
    calibration = CalibrationConfig(**(merged.get("calibration") or {}))

    return VideoConfig(
        pool_length_m=float(merged.get("pool_length_m", 50)),
        lane_number=merged.get("lane_number"),
        known_markers=known_markers,
        calibration=calibration,
        camera_view=str(merged.get("camera_view", "side")),
        fps_override=merged.get("fps_override"),
        includes_start=bool(merged.get("includes_start", True)),
        includes_turn=bool(merged.get("includes_turn", True)),
        includes_finish=bool(merged.get("includes_finish", True)),
        process_every_n=max(1, int(merged.get("process_every_n", 1))),
        pose_backend=str(merged.get("pose_backend", "mediapipe")),
        pose_keypoints_input_csv=merged.get("pose_keypoints_input_csv"),
        manual_events=merged.get("manual_events") or {},
        thresholds=merged["thresholds"],
        stroke_params=merged["stroke_params"],
    )


def config_to_dict(config: VideoConfig) -> Dict[str, Any]:
    return asdict(config)


def save_config(path: str | Path, config: VideoConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(config), f, sort_keys=False)
