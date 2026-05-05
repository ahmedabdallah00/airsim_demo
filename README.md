# airsim_demo

AirSim + Cesium demo for visualizing a drone on a live map, streaming the camera view, following GeoJSON waypoint missions, and exporting detected object coordinates to GeoJSON.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-airsim-monitor.txt
```

## Run Demo

Mock mode, useful when AirSim is not running:

```bash
python3 airsim_cesium_monitor/backend_monitor.py \
  --mock \
  --host 0.0.0.0 \
  --port 8088 \
  --stream-frames \
  --mission-geojson runs/mission_waypoints.geojson \
  --mission-speed-ms 5 \
  --mission-arrival-m 3 \
  --mission-loop \
  --log-jsonl runs/mission_detect_geo.jsonl
```

Open:

```text
http://localhost:8088
```

## Export Detection Points

```bash
python3 jsonl_detections_to_geojson.py \
  --in-jsonl runs/mission_detect_geo.jsonl \
  --out-geojson runs/mission_detect_points.geojson
```

## Notes

- The dashboard can use AirSim real mode or `--mock` mode.
- The frontend supports local drone GLB models under `airsim_cesium_monitor/web/models/`.
- GeoJSON missions use `[longitude, latitude, altitude]` coordinates.
