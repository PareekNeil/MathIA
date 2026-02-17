from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .calibration import CalibrationTransform
from .config import VideoConfig


def _time(events: Dict[str, Dict[str, Any]], key: str) -> Optional[float]:
    v = events.get(key, {}).get("time_s")
    return None if v is None else float(v)


def _frame(events: Dict[str, Dict[str, Any]], key: str) -> Optional[int]:
    v = events.get(key, {}).get("frame_idx")
    return None if v is None else int(v)


def _delta(a: Optional[float], b: Optional[float]) -> float:
    if a is None or b is None:
        return float("nan")
    return float(b - a)


def _abs_x_at(derived: pd.DataFrame, frame_idx: Optional[int]) -> Optional[float]:
    if frame_idx is None:
        return None
    row = derived[derived["frame_idx"] == frame_idx]
    if row.empty:
        return None
    return float(row["X_m"].iloc[0])


def _valid_order(vals: List[Optional[float]]) -> bool:
    filtered = [v for v in vals if v is not None]
    return all(b >= a for a, b in zip(filtered[:-1], filtered[1:]))


def compute_metrics_summary(
    video_id: str,
    fps: float,
    pool_length_m: float,
    events: Dict[str, Dict[str, Any]],
    derived: pd.DataFrame,
    strokes: Dict[str, Any],
    calibration: CalibrationTransform,
    config: VideoConfig,
) -> Dict[str, Any]:
    t_entry = _time(events, "entry")
    t_b1 = _time(events, "breakout1")
    t_touch = _time(events, "touch50")
    t_push = _time(events, "pushoff")
    t_b2 = _time(events, "breakout2")
    t_finish = _time(events, "finish")

    T_air = _delta(0.0, t_entry)
    T_UW1 = _delta(t_entry, t_b1)
    T_S1 = _delta(t_b1, t_touch if config.includes_turn else t_finish)
    T_turn = _delta(t_touch, t_push) if config.includes_turn else float("nan")
    T_UW2 = _delta(t_push, t_b2) if config.includes_turn else float("nan")
    T_S2 = _delta(t_b2, t_finish) if config.includes_turn else float("nan")
    T_total = _delta(0.0, t_finish)

    quality_flags: List[str] = []

    # Distances along swim axis (metres only if calibrated).
    d_UW1_m = float("nan")
    d_UW2_m = float("nan")
    d_S1_m = float("nan")
    d_S2_m = float("nan")

    if calibration.has_metric_scale():
        x_entry = _abs_x_at(derived, _frame(events, "entry"))
        x_b1 = _abs_x_at(derived, _frame(events, "breakout1"))
        x_touch = _abs_x_at(derived, _frame(events, "touch50")) if config.includes_turn else None
        x_push = _abs_x_at(derived, _frame(events, "pushoff")) if config.includes_turn else None
        x_b2 = _abs_x_at(derived, _frame(events, "breakout2")) if config.includes_turn else None
        x_finish = _abs_x_at(derived, _frame(events, "finish"))

        if x_entry is not None and x_b1 is not None:
            d_UW1_m = abs(x_b1 - x_entry)

        if config.includes_turn and x_push is not None and x_b2 is not None:
            d_UW2_m = abs(x_b2 - x_push)

        if config.includes_turn:
            if not np.isnan(d_UW1_m):
                d_S1_m = max(0.0, pool_length_m - d_UW1_m)
            if not np.isnan(d_UW2_m):
                d_S2_m = max(0.0, pool_length_m - d_UW2_m)
        else:
            if x_entry is not None and x_finish is not None and not np.isnan(d_UW1_m):
                total_seg = abs(x_finish - x_entry)
                d_S1_m = max(0.0, total_seg - d_UW1_m)

    else:
        quality_flags.append("NO_METRIC_CALIBRATION")

    if not np.isnan(d_UW1_m) and d_UW1_m > 15.0:
        quality_flags.append("UW1_GT_15M_LIMIT")
    if not np.isnan(d_UW2_m) and d_UW2_m > 15.0:
        quality_flags.append("UW2_GT_15M_LIMIT")

    v_UW1 = d_UW1_m / T_UW1 if not np.isnan(d_UW1_m) and T_UW1 and T_UW1 > 0 else float("nan")
    v_S1 = d_S1_m / T_S1 if not np.isnan(d_S1_m) and T_S1 and T_S1 > 0 else float("nan")
    v_UW2 = d_UW2_m / T_UW2 if not np.isnan(d_UW2_m) and T_UW2 and T_UW2 > 0 else float("nan")
    v_S2 = d_S2_m / T_S2 if not np.isnan(d_S2_m) and T_S2 and T_S2 > 0 else float("nan")

    strokes_S1 = int(strokes.get("S1", {}).get("cycles", 0) or 0)
    strokes_S2 = int(strokes.get("S2", {}).get("cycles", 0) or 0)

    SR1 = strokes_S1 / T_S1 if T_S1 and T_S1 > 0 else float("nan")
    SR2 = strokes_S2 / T_S2 if T_S2 and T_S2 > 0 else float("nan")

    DPS1 = d_S1_m / strokes_S1 if (not np.isnan(d_S1_m) and strokes_S1 > 0) else float("nan")
    DPS2 = d_S2_m / strokes_S2 if (not np.isnan(d_S2_m) and strokes_S2 > 0) else float("nan")

    order = [t_entry, t_b1, t_touch, t_push, t_b2, t_finish] if config.includes_turn else [t_entry, t_b1, t_finish]
    if not _valid_order(order):
        quality_flags.append("EVENT_ORDER_WARNING")

    confidences = [
        events.get(k, {}).get("confidence")
        for k in ["entry", "breakout1", "touch50", "pushoff", "breakout2", "finish"]
    ]
    conf = [float(c) for c in confidences if c is not None]
    mean_conf = float(np.mean(conf)) if conf else 0.4

    uncertainty_time_s = (1.0 / fps if fps > 0 else 0.04) * (1.0 + 2.0 * (1.0 - mean_conf))
    quality_map = {"good": 0.20, "medium": 0.45, "low": 0.75, "poor": 1.25, "unknown": 0.9}
    uncertainty_dist_m = quality_map.get(calibration.calibration_quality, 0.9)

    if calibration.calibration_quality in {"low", "poor"}:
        quality_flags.append(f"CALIBRATION_{calibration.calibration_quality.upper()}")

    if np.isnan(T_total) or T_total < 0:
        quality_flags.append("TOTAL_TIME_INVALID")

    summary = {
        "video_id": video_id,
        "fps": float(fps),
        "pool_length_m": float(pool_length_m),
        "t_entry": t_entry,
        "t_breakout1": t_b1,
        "t_touch50": t_touch,
        "t_pushoff": t_push,
        "t_breakout2": t_b2,
        "t_finish": t_finish,
        "T_air": T_air,
        "T_UW1": T_UW1,
        "T_S1": T_S1,
        "T_turn": T_turn,
        "T_UW2": T_UW2,
        "T_S2": T_S2,
        "T_total": T_total,
        "d_UW1_m": d_UW1_m,
        "d_UW2_m": d_UW2_m,
        "d_S1_m": d_S1_m,
        "d_S2_m": d_S2_m,
        "v_UW1": v_UW1,
        "v_S1": v_S1,
        "v_UW2": v_UW2,
        "v_S2": v_S2,
        "strokes_S1": strokes_S1,
        "strokes_S2": strokes_S2,
        "SR1": SR1,
        "SR2": SR2,
        "DPS1": DPS1,
        "DPS2": DPS2,
        "quality_flags": ";".join(sorted(set(quality_flags))) if quality_flags else "",
        "uncertainty_time_s": float(uncertainty_time_s),
        "uncertainty_dist_m": float(uncertainty_dist_m),
    }
    return summary
