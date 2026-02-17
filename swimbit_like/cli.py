from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import pandas as pd

from .pipeline import run_batch_analysis, run_video_analysis
from .report import generate_debug_report


def _print(msg: str) -> None:
    print(msg, file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    def progress(p: float, msg: str) -> None:
        pct = int(round(p * 100))
        _print(f"[{pct:3d}%] {msg}")

    result = run_video_analysis(
        video_path=args.video,
        config_path=args.config,
        out_root=args.out,
        video_id=args.video_id,
        progress_callback=progress,
        render_overlays=not args.no_overlays,
    )
    _print(f"Output: {result['output_dir']}")
    print(json.dumps(result["metrics_summary"], indent=2))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    results = run_batch_analysis(
        videos_dir=args.videos,
        configs_dir=args.configs,
        out_root=args.out,
        render_overlays=not args.no_overlays,
    )
    _print(f"Processed {len(results)} videos")
    rows = [r["metrics_summary"] for r in results]
    if rows:
        print(pd.DataFrame(rows).to_csv(index=False))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) / args.video_id
    if not out_dir.exists():
        raise FileNotFoundError(f"Output folder not found: {out_dir}")

    events = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    calibration = json.loads((out_dir / "calibration_transform.json").read_text(encoding="utf-8"))

    # config_used.yaml is not required to regenerate report; include if present.
    config_used = {}
    cfg_yaml = out_dir / "config_used.yaml"
    if cfg_yaml.exists():
        try:
            import yaml

            config_used = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8")) or {}
        except Exception:
            config_used = {"note": "Could not parse config_used.yaml"}

    plot_paths = {}
    plots_dir = out_dir / "plots"
    if plots_dir.exists():
        for p in plots_dir.glob("*.png"):
            plot_paths[p.stem] = str(p)

    report_path = generate_debug_report(
        out_dir=str(out_dir),
        video_id=args.video_id,
        video_meta={
            "video_id": args.video_id,
            "note": "Regenerated report from stored artifacts",
        },
        config_used=config_used,
        calibration_json=calibration,
        events=events,
        metrics_summary=metrics,
        plot_paths=plot_paths,
    )

    _print(f"Report written: {report_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="swim-analyze", description="Explainable butterfly race analysis")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run analysis on one video")
    run_p.add_argument("--video", required=True, help="Path to video file")
    run_p.add_argument("--config", required=True, help="Path to per-video config YAML/JSON")
    run_p.add_argument("--out", required=True, help="Output root directory")
    run_p.add_argument("--video_id", default=None, help="Optional override for output folder id")
    run_p.add_argument("--no-overlays", action="store_true", help="Skip overlay video rendering")
    run_p.set_defaults(func=cmd_run)

    batch_p = sub.add_parser("batch", help="Run batch analysis")
    batch_p.add_argument("--videos", required=True, help="Folder with videos")
    batch_p.add_argument("--configs", required=True, help="Folder with config files matched by video stem")
    batch_p.add_argument("--out", required=True, help="Output root directory")
    batch_p.add_argument("--no-overlays", action="store_true", help="Skip overlay video rendering")
    batch_p.set_defaults(func=cmd_batch)

    report_p = sub.add_parser("report", help="Regenerate HTML report for one video id")
    report_p.add_argument("--video_id", required=True, help="Video id/output folder name")
    report_p.add_argument("--out", required=True, help="Output root directory")
    report_p.set_defaults(func=cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
