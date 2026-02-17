from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import json
import pandas as pd


def _json_pretty(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def _event_table(events: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for name, ev in events.items():
        rows.append(
            {
                "event": name,
                "time_s": ev.get("time_s"),
                "frame_idx": ev.get("frame_idx"),
                "confidence": ev.get("confidence"),
                "method_used": ev.get("method_used"),
                "supporting_signals": _json_pretty(ev.get("supporting_signals", {})),
                "thresholds_used": _json_pretty(ev.get("thresholds_used", {})),
                "manual_correction": _json_pretty(ev.get("manual_correction", {})) if ev.get("manual_correction") else "",
            }
        )
    return pd.DataFrame(rows)


def generate_debug_report(
    out_dir: str,
    video_id: str,
    video_meta: Dict[str, Any],
    config_used: Dict[str, Any],
    calibration_json: Dict[str, Any],
    events: Dict[str, Dict[str, Any]],
    metrics_summary: Dict[str, Any],
    plot_paths: Dict[str, str],
) -> str:
    out = Path(out_dir)
    report_path = out / "debug_report.html"

    event_df = _event_table(events)
    event_html = event_df.to_html(index=False, escape=False)
    metric_df = pd.DataFrame([metrics_summary])
    metric_html = metric_df.to_html(index=False)

    image_blocks = []
    for name, p in plot_paths.items():
        rel = Path(p).relative_to(out)
        image_blocks.append(f"<h3>{name}</h3><img src=\"{rel.as_posix()}\" style=\"max-width:100%;height:auto;\" />")

    # Include event thumbnails if present.
    overlays_dir = out / "overlays"
    if overlays_dir.exists():
        thumbs = sorted(overlays_dir.glob("event_*.png"))
        if thumbs:
            image_blocks.append("<h2>Event Thumbnails</h2>")
            for p in thumbs:
                rel = p.relative_to(out)
                image_blocks.append(f"<div><h4>{p.stem}</h4><img src=\"{rel.as_posix()}\" style=\"max-width:540px;height:auto;\"/></div>")

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Swim Analysis Debug Report - {video_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; margin: 24px; color: #111; }}
    h1, h2, h3 {{ margin-bottom: 0.4rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 8px 0 24px 0; font-size: 13px; }}
    th, td {{ border: 1px solid #ddd; padding: 6px; vertical-align: top; }}
    th {{ background: #f5f5f5; }}
    pre {{ background: #f7f7f7; padding: 10px; border: 1px solid #ddd; overflow-x: auto; }}
    .section {{ margin-bottom: 28px; }}
  </style>
</head>
<body>
  <h1>Swim Analysis Debug Report</h1>
  <div class="section">
    <h2>Video</h2>
    <pre>{_json_pretty(video_meta)}</pre>
  </div>

  <div class="section">
    <h2>Metrics Summary</h2>
    {metric_html}
  </div>

  <div class="section">
    <h2>Events (Transparency Table)</h2>
    {event_html}
  </div>

  <div class="section">
    <h2>Calibration Transform</h2>
    <pre>{_json_pretty(calibration_json)}</pre>
  </div>

  <div class="section">
    <h2>Config Used</h2>
    <pre>{_json_pretty(config_used)}</pre>
  </div>

  <div class="section">
    <h2>Diagnostic Plots</h2>
    {''.join(image_blocks)}
  </div>

  <div class="section">
    <h2>Output Files</h2>
    <ul>
      <li><code>pose_keypoints.csv</code></li>
      <li><code>derived_signals.csv</code></li>
      <li><code>events.json</code></li>
      <li><code>metrics_summary.csv</code></li>
      <li><code>metrics_summary.json</code></li>
      <li><code>overlays/annotated_overlay.mp4</code></li>
      <li><code>overlays/event_*.mp4</code></li>
    </ul>
  </div>
</body>
</html>
"""

    report_path.write_text(html, encoding="utf-8")
    return str(report_path)
