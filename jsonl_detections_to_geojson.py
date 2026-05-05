#!/usr/bin/env python3
"""
Convert backend monitor JSONL stream logs into ArcGIS-ready GeoJSON points.

Expected input: JSONL produced by
  airsim_cesium_monitor/backend_monitor.py --log-jsonl <path>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert monitor JSONL detections to GeoJSON.")
    p.add_argument("--in-jsonl", required=True, type=str, help="Path to telemetry+detection JSONL.")
    p.add_argument("--out-geojson", required=True, type=str, help="Output GeoJSON file path.")
    p.add_argument("--min-score", default=0.0, type=float, help="Optional min detection score filter.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.in_jsonl).expanduser().resolve()
    out_path = Path(args.out_geojson).expanduser().resolve()

    if not in_path.is_file():
        raise SystemExit(f"Input JSONL not found: {in_path}")

    features: list[dict] = []
    frames = 0
    detections_seen = 0

    for ln in in_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        payload = json.loads(s)
        frames += 1
        ts = payload.get("ts")
        frame_id = payload.get("frame_id")
        telem = payload.get("telemetry", {}) if isinstance(payload, dict) else {}
        drone_lat = telem.get("lat")
        drone_lon = telem.get("lon")
        drone_alt = telem.get("alt_m")

        for d in payload.get("detections", []):
            detections_seen += 1
            if not isinstance(d, dict):
                continue
            score = float(d.get("score", 0.0) or 0.0)
            if score < args.min_score:
                continue
            if "latitude_deg" not in d or "longitude_deg" not in d:
                continue

            obj_lat = float(d["latitude_deg"])
            obj_lon = float(d["longitude_deg"])
            feat = {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [obj_lon, obj_lat]},
                "properties": {
                    "ts": ts,
                    "frame_id": frame_id,
                    "class_name": d.get("class_name", "object"),
                    "class_id": d.get("class_id", -1),
                    "score": score,
                    "bbox_xyxy": d.get("bbox_xyxy", []),
                    "drone_lat": drone_lat,
                    "drone_lon": drone_lon,
                    "drone_alt_m": drone_alt,
                },
            }
            features.append(feat)

    fc = {"type": "FeatureCollection", "features": features}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fc, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "input_jsonl": str(in_path),
                "output_geojson": str(out_path),
                "frames_read": frames,
                "detections_seen": detections_seen,
                "features_written": len(features),
                "min_score": args.min_score,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

