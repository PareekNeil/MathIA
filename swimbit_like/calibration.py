from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import VideoConfig


@dataclass
class CalibrationTransform:
    mode: str
    pool_length_m: float
    homography: Optional[np.ndarray] = None
    axis_origin_px: Optional[Tuple[float, float]] = None
    axis_unit_px: Optional[Tuple[float, float]] = None
    meters_per_pixel: Optional[float] = None
    lane_width_m: float = 2.5
    wall_line_points: Optional[List[List[float]]] = None
    marker15_line_points: Optional[List[List[float]]] = None
    waterline_points: Optional[List[List[float]]] = None
    estimated_waterline_y_px: Optional[float] = None
    calibration_quality: str = "unknown"
    notes: Optional[List[str]] = None

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        if self.homography is not None:
            out["homography"] = self.homography.tolist()
        return out

    def has_metric_scale(self) -> bool:
        return self.mode in {"A", "B"} and (self.homography is not None or self.meters_per_pixel is not None)

    def px_to_pool(self, x_px: np.ndarray, y_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x_px, dtype=float)
        y = np.asarray(y_px, dtype=float)

        if self.mode == "A" and self.homography is not None:
            pts = np.column_stack([x, y]).astype(np.float32).reshape(-1, 1, 2)
            mapped = cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)
            return mapped[:, 0], mapped[:, 1]

        if self.mode == "B" and self.axis_origin_px and self.axis_unit_px and self.meters_per_pixel:
            origin = np.asarray(self.axis_origin_px, dtype=float)
            axis = np.asarray(self.axis_unit_px, dtype=float)
            pts = np.column_stack([x, y])
            rel = pts - origin
            proj_px = rel @ axis
            x_m = proj_px * self.meters_per_pixel
            # Keep orthogonal offset in metres if lane width scale assumed same as x-scale.
            orth = rel @ np.array([-axis[1], axis[0]])
            y_m = orth * self.meters_per_pixel
            return x_m, y_m

        return x, y


def _as_float_points(points: Optional[List[List[float]]]) -> Optional[np.ndarray]:
    if not points:
        return None
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


def _estimate_waterline_by_edges(frame: np.ndarray) -> Optional[float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    h, w = gray.shape[:2]

    # Search only middle/top region where surface usually appears in side view.
    region = edges[: int(0.65 * h), :]
    lines = cv2.HoughLinesP(region, 1, np.pi / 180, threshold=80, minLineLength=w // 4, maxLineGap=25)
    if lines is None:
        return None

    best = None
    best_score = -1
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = line
        dy = abs(y2 - y1)
        dx = abs(x2 - x1)
        if dx < 1:
            continue
        slope = dy / dx
        if slope > 0.12:
            continue
        length = np.hypot(dx, dy)
        score = length
        if score > best_score:
            best_score = score
            best = (x1, y1, x2, y2)

    if best is None:
        return None
    _, y1, _, y2 = best
    return float((y1 + y2) / 2.0)


def _axis_from_points(points: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    p0, p1 = points[:2]
    vec = p1 - p0
    n = np.linalg.norm(vec)
    if n < 1e-8:
        return (float(p0[0]), float(p0[1])), (1.0, 0.0)
    unit = vec / n
    return (float(p0[0]), float(p0[1])), (float(unit[0]), float(unit[1]))


def _axis_from_wall_line(wall_line: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    p0, p1 = wall_line
    wall_vec = p1 - p0
    if np.linalg.norm(wall_vec) < 1e-8:
        return (float(p0[0]), float(p0[1])), (1.0, 0.0)
    wall_unit = wall_vec / np.linalg.norm(wall_vec)
    # Perpendicular to wall.
    axis = np.array([-wall_unit[1], wall_unit[0]], dtype=float)
    # Prefer rightward positive x in image when ambiguous.
    if axis[0] < 0:
        axis *= -1
    origin = (wall_line[0] + wall_line[1]) / 2.0
    return (float(origin[0]), float(origin[1])), (float(axis[0]), float(axis[1]))


def build_calibration(config: VideoConfig, reference_frame: Optional[np.ndarray] = None) -> CalibrationTransform:
    mode = (config.calibration.mode or "C").upper()
    pool_length_m = float(config.pool_length_m)
    notes: List[str] = []

    wall_line = _as_float_points(config.known_markers.wall_line_points)
    marker15 = _as_float_points(config.known_markers.marker15_line_points)
    waterline = _as_float_points(config.known_markers.waterline_points)

    estimated_waterline = None
    if waterline is not None:
        estimated_waterline = float(np.mean(waterline[:, 1]))
        notes.append("Waterline taken from user clicks")
    elif reference_frame is not None and config.camera_view == "side":
        estimated_waterline = _estimate_waterline_by_edges(reference_frame)
        if estimated_waterline is not None:
            notes.append("Waterline estimated by edge/Hough detection")

    if mode == "A":
        src = _as_float_points(config.calibration.homography_points_px)
        if src is None or len(src) < 4:
            notes.append("Mode A requested but missing homography_points_px; falling back to Mode C")
            return CalibrationTransform(
                mode="C",
                pool_length_m=pool_length_m,
                wall_line_points=config.known_markers.wall_line_points,
                marker15_line_points=config.known_markers.marker15_line_points,
                waterline_points=config.known_markers.waterline_points,
                estimated_waterline_y_px=estimated_waterline,
                calibration_quality="poor",
                notes=notes,
            )

        src = src[:4].astype(np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [0.0, config.calibration.lane_width_m],
                [pool_length_m, config.calibration.lane_width_m],
                [pool_length_m, 0.0],
            ],
            dtype=np.float32,
        )
        H, ok = cv2.findHomography(src, dst, method=0)
        quality = "good" if ok is not None else "poor"
        if H is None:
            notes.append("Homography solve failed; falling back to Mode C")
            return CalibrationTransform(
                mode="C",
                pool_length_m=pool_length_m,
                wall_line_points=config.known_markers.wall_line_points,
                marker15_line_points=config.known_markers.marker15_line_points,
                waterline_points=config.known_markers.waterline_points,
                estimated_waterline_y_px=estimated_waterline,
                calibration_quality="poor",
                notes=notes,
            )
        notes.append("Mode A homography established")
        return CalibrationTransform(
            mode="A",
            pool_length_m=pool_length_m,
            homography=H,
            lane_width_m=config.calibration.lane_width_m,
            wall_line_points=config.known_markers.wall_line_points,
            marker15_line_points=config.known_markers.marker15_line_points,
            waterline_points=config.known_markers.waterline_points,
            estimated_waterline_y_px=estimated_waterline,
            calibration_quality=quality,
            notes=notes,
        )

    if mode == "B":
        axis_points = _as_float_points(config.calibration.axis_points_px)
        if axis_points is not None and len(axis_points) >= 2:
            axis_origin, axis_unit = _axis_from_points(axis_points)
            notes.append("Axis from calibration.axis_points_px")
        elif wall_line is not None and len(wall_line) >= 2:
            axis_origin, axis_unit = _axis_from_wall_line(wall_line)
            notes.append("Axis inferred as perpendicular to wall_line_points")
        else:
            axis_origin, axis_unit = (0.0, 0.0), (1.0, 0.0)
            notes.append("Axis defaulted to image +x")

        known_pts = _as_float_points(config.calibration.known_distance_points_px)
        known_distance_m = config.calibration.known_distance_m
        meters_per_pixel = None
        quality = "medium"

        if known_pts is not None and len(known_pts) >= 2 and known_distance_m and known_distance_m > 0:
            px_dist = float(np.linalg.norm(known_pts[1] - known_pts[0]))
            if px_dist > 1e-6:
                meters_per_pixel = known_distance_m / px_dist
                notes.append("Scale from known_distance_points_px")
        if meters_per_pixel is None and axis_points is not None and len(axis_points) >= 2:
            px_dist = float(np.linalg.norm(axis_points[1] - axis_points[0]))
            if px_dist > 1e-6:
                meters_per_pixel = pool_length_m / px_dist
                quality = "low"
                notes.append("Scale inferred from axis length ~= pool length")
        if meters_per_pixel is None:
            meters_per_pixel = 1.0
            quality = "poor"
            notes.append("No valid scale; outputs are effectively pixel-scale")

        return CalibrationTransform(
            mode="B",
            pool_length_m=pool_length_m,
            axis_origin_px=axis_origin,
            axis_unit_px=axis_unit,
            meters_per_pixel=meters_per_pixel,
            lane_width_m=config.calibration.lane_width_m,
            wall_line_points=config.known_markers.wall_line_points,
            marker15_line_points=config.known_markers.marker15_line_points,
            waterline_points=config.known_markers.waterline_points,
            estimated_waterline_y_px=estimated_waterline,
            calibration_quality=quality,
            notes=notes,
        )

    notes.append("Mode C: no calibration; distances less reliable")
    return CalibrationTransform(
        mode="C",
        pool_length_m=pool_length_m,
        wall_line_points=config.known_markers.wall_line_points,
        marker15_line_points=config.known_markers.marker15_line_points,
        waterline_points=config.known_markers.waterline_points,
        estimated_waterline_y_px=estimated_waterline,
        calibration_quality="poor",
        notes=notes,
    )
