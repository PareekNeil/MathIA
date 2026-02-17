# Swim Analysis (Butterfly)

Explainable Python pipeline for butterfly swimming video analysis.

It ingests one or more videos, runs pose estimation, applies user-assisted calibration, detects race events with confidence/threshold traces, computes phase and stroke metrics, and exports transparent debug artifacts so you can inspect exactly which points and rules were used.

## Features

- Multi-video processing with per-video config.
- Pose extraction (MediaPipe Pose by default) with plugin interface for future backends.
- 3 calibration modes:
  - Mode A: 4-point homography (recommended)
  - Mode B: axis + known-distance scaling
  - Mode C: no calibration (pixel-only output with warnings)
- Event detection with traceability:
  - entry, breakout1, touch, push-off, breakout2, finish
  - confidence score + method + supporting signals + thresholds
  - manual overrides preserved (original + corrected)
- Metrics:
  - phase times: `T_air, T_UW1, T_S1, T_turn, T_UW2, T_S2, T_total`
  - distances/speeds: underwater/surface segments
  - stroke rate (SR), distance per stroke (DPS)
- Exports:
  - summary CSV/JSON
  - frame-by-frame keypoints + derived signals CSV
  - overlays + plots
  - HTML debug report

## Install

```bash
cd /Users/class/Desktop/Math IA - math/swim_analysis
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
# or: pip install -r requirements.txt
```

## Quick Start

```bash
swim-analyze run \
  --video /path/to/video.mp4 \
  --config /path/to/video_config.yaml \
  --out /Users/class/Desktop/Math IA - math/swim_analysis/outputs
```

Batch:

```bash
swim-analyze batch \
  --videos /path/to/videos \
  --configs /path/to/configs \
  --out /Users/class/Desktop/Math IA - math/swim_analysis/outputs
```

Report regeneration:

```bash
swim-analyze report --video_id my_video --out /Users/class/Desktop/Math IA - math/swim_analysis/outputs
```

## Streamlit App

```bash
streamlit run /Users/class/Desktop/Math IA - math/swim_analysis/swimbit_like/app_streamlit.py
```

In the app you can:
- load/upload video and config
- set calibration points and save config
- run analysis with progress
- inspect detected events and nudge frame indices
- rerun metrics/report after correction

## Config Example

See `/Users/class/Desktop/Math IA - math/swim_analysis/examples/sample_config.yaml`.

Key fields:
- `pool_length_m`
- `camera_view` (`side`, `end`, `diagonal`, `underwater`)
- `fps_override`
- `includes_start`, `includes_turn`, `includes_finish`
- `known_markers.wall_line_points`
- `known_markers.marker15_line_points`
- `calibration.mode` (`A`, `B`, `C`)
- `manual_events` (optional corrections)

## Output Structure

For each video id:

```
outputs/
  <video_id>/
    config_used.yaml
    pose_keypoints.csv
    derived_signals.csv
    events.json
    metrics_summary.json
    metrics_summary.csv
    plots/
    overlays/
    debug_report.html
```

## Output Interpretation

- `pose_keypoints.csv`: per-frame keypoint positions/confidence.
- `derived_signals.csv`: smoothed trajectories, speed, waterline references, state probabilities.
- `events.json`: event decision details including methods/signals/thresholds/confidence and manual corrections.
- `metrics_summary.*`: phase times, distances, SR, DPS, uncertainty estimates, quality flags.
- `overlays/`: annotated video and event clips.
- `debug_report.html`: consolidated explanation for auditability.

## Calibration Guidance

- Prefer **Mode A** when the plane geometry is visible.
- Use **Mode B** if only a known segment is available.
- Use **Mode C** only if calibration is impossible; distances will be in pixels or lower confidence metres.

Recommended clicks:
- wall lines
- optional 15m marker
- optional waterline points (side view)

## Limitations

- Occlusions/splash can reduce keypoint quality and event confidence.
- Single-camera diagonal/end views can make wall-contact timing ambiguous.
- Underwater-only clips cannot rely on waterline logic for breakout.
- MediaPipe may fail in low light or heavy motion blur.

## Recommended Filming Setup

- Stable tripod, minimal panning.
- Side view aligned with swim lane where possible.
- Keep both wall and swimmer visible near turn/finish.
- 60+ FPS preferred for cleaner touch/push-off detection.
- Avoid severe perspective skew unless Mode A calibration points are available.

## Testing

```bash
pytest
```

Synthetic tests verify:
- files are produced
- event ordering constraints
- non-negative phase durations
