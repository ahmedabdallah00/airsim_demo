# AirSim + Cesium Monitor (Minimal Scaffold)

This provides a lightweight real-time monitoring stack when Isaac Sim is too heavy:

- AirSim drone telemetry + camera feed
- Optional YOLO inference
- Cesium web map with live drone position, trail, and detections

## 1) Install deps

```bash
pip install -r requirements-airsim-monitor.txt
```

## 2) Ensure AirSim is running

- Unreal + AirSim scene should be active.
- API server should be reachable on `127.0.0.1`.

## 3) Launch backend

No model (telemetry + frames only):

```bash
python3 airsim_cesium_monitor/backend_monitor.py \
  --airsim-ip 127.0.0.1 \
  --host 0.0.0.0 \
  --port 8088 \
  --stream-frames \
  --hz 5
```

With YOLO detection:

```bash
python3 airsim_cesium_monitor/backend_monitor.py \
  --airsim-ip 127.0.0.1 \
  --host 0.0.0.0 \
  --port 8088 \
  --stream-frames \
  --model yolo11n.pt \
  --conf 0.35 \
  --imgsz 960 \
  --hz 4
```

With GeoJSON waypoint mission (sequential GPS navigation):

```bash
python3 airsim_cesium_monitor/backend_monitor.py \
  --airsim-ip 127.0.0.1 \
  --host 0.0.0.0 \
  --port 8088 \
  --stream-frames \
  --mission-geojson runs/mission_waypoints.geojson \
  --mission-speed-ms 5 \
  --mission-arrival-m 3 \
  --mission-loop
```

## 4) Open dashboard

In browser:

```
http://localhost:8088
```

## Notes

- If AirSim GPS returns zero, the backend uses fallback anchor lat/lon and local ENU pose.
- Detections are currently rendered as jittered points around drone marker for monitoring UX.
- Mission GeoJSON accepts `Point`, `LineString`, or `FeatureCollection` (uses `[lon, lat, alt?]` order).
- When mission mode is enabled, waypoints are traversed sequentially; optional loop mode repeats mission.
- To persist stream events, add:

```bash
--log-jsonl runs/airsim_monitor_stream.jsonl
```

