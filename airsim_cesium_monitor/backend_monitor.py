#!/usr/bin/env python3
"""
Minimal AirSim + Cesium monitoring backend.

Features:
- Polls AirSim drone telemetry
- Captures camera frames
- Optional YOLO inference on frames
- Streams telemetry + detections over Socket.IO
- Serves Cesium web dashboard
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Python 3.10+ removed these aliases from collections.
# Old tornado/msgpack-rpc stacks (used by AirSim dependency chain) may still require them.
if not hasattr(collections, "MutableMapping"):
    import collections.abc

    collections.MutableMapping = collections.abc.MutableMapping  # type: ignore[attr-defined]
if not hasattr(collections, "Mapping"):
    import collections.abc

    collections.Mapping = collections.abc.Mapping  # type: ignore[attr-defined]
if not hasattr(collections, "MutableSet"):
    import collections.abc

    collections.MutableSet = collections.abc.MutableSet  # type: ignore[attr-defined]

from flask import Flask, jsonify, render_template, send_from_directory
from flask_socketio import SocketIO


def _try_import_airsim():
    try:
        import airsim  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("AirSim Python API not installed. pip install airsim") from exc
    return airsim


def _try_import_yolo(model_path: str):
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Ultralytics not installed. pip install ultralytics") from exc
    return YOLO(model_path)


EARTH_RADIUS_M = 6378137.0


@dataclass
class MonitorState:
    last_lat: float
    last_lon: float
    last_alt: float
    frame_count: int = 0


@dataclass
class Waypoint:
    latitude_deg: float
    longitude_deg: float
    altitude_m: float


class GeoMission:
    def __init__(self, waypoints: list[Waypoint], arrival_m: float, loop: bool) -> None:
        self.waypoints = waypoints
        self.arrival_m = max(0.5, float(arrival_m))
        self.loop = loop
        self.index = 0
        self.completed = False

    def current(self) -> Waypoint | None:
        if self.completed or not self.waypoints:
            return None
        if self.index < 0 or self.index >= len(self.waypoints):
            return None
        return self.waypoints[self.index]

    def mark_if_arrived(self, lat: float, lon: float) -> bool:
        wp = self.current()
        if wp is None:
            return False
        dist = haversine_m(lat, lon, wp.latitude_deg, wp.longitude_deg)
        if dist > self.arrival_m:
            return False
        self.index += 1
        if self.index >= len(self.waypoints):
            if self.loop and self.waypoints:
                self.index = 0
            else:
                self.completed = True
        return True


def enu_to_latlon(lat0: float, lon0: float, east_m: float, north_m: float) -> tuple[float, float]:
    dlat = north_m / EARTH_RADIUS_M * (180.0 / math.pi)
    dlon = east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat0))) * (180.0 / math.pi)
    return lat0 + dlat, lon0 + dlon


def latlon_to_enu(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
    dlat = (lat - lat0) * (math.pi / 180.0)
    dlon = (lon - lon0) * (math.pi / 180.0)
    north_m = dlat * EARTH_RADIUS_M
    east_m = dlon * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    return east_m, north_m


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _geojson_coord_to_waypoint(coords: list[float], default_alt: float) -> Waypoint:
    if len(coords) < 2:
        raise ValueError("GeoJSON coordinate must have [lon, lat] at minimum.")
    lon = float(coords[0])
    lat = float(coords[1])
    alt = float(coords[2]) if len(coords) >= 3 else float(default_alt)
    return Waypoint(latitude_deg=lat, longitude_deg=lon, altitude_m=alt)


def load_geojson_waypoints(path: Path, default_alt: float) -> list[Waypoint]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[Waypoint] = []
    gtype = str(data.get("type", ""))
    if gtype == "FeatureCollection":
        for feat in data.get("features", []):
            geom = feat.get("geometry", {}) if isinstance(feat, dict) else {}
            if not isinstance(geom, dict):
                continue
            kind = str(geom.get("type", ""))
            coords = geom.get("coordinates", [])
            if kind == "Point" and isinstance(coords, list):
                out.append(_geojson_coord_to_waypoint(coords, default_alt))
            elif kind == "LineString" and isinstance(coords, list):
                for c in coords:
                    if isinstance(c, list):
                        out.append(_geojson_coord_to_waypoint(c, default_alt))
    elif gtype == "Feature":
        geom = data.get("geometry", {})
        if isinstance(geom, dict):
            kind = str(geom.get("type", ""))
            coords = geom.get("coordinates", [])
            if kind == "Point" and isinstance(coords, list):
                out.append(_geojson_coord_to_waypoint(coords, default_alt))
            elif kind == "LineString" and isinstance(coords, list):
                for c in coords:
                    if isinstance(c, list):
                        out.append(_geojson_coord_to_waypoint(c, default_alt))
    elif gtype == "LineString" and isinstance(data.get("coordinates", []), list):
        for c in data["coordinates"]:
            if isinstance(c, list):
                out.append(_geojson_coord_to_waypoint(c, default_alt))
    elif gtype == "Point" and isinstance(data.get("coordinates", []), list):
        out.append(_geojson_coord_to_waypoint(data["coordinates"], default_alt))
    if not out:
        raise ValueError(f"No waypoint points found in GeoJSON: {path}")
    return out


def bgr_to_jpeg_data_url(bgr: np.ndarray, quality: int = 75) -> str:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def extract_yolo_detections(model: Any, bgr: np.ndarray, conf: float, imgsz: int) -> list[dict[str, Any]]:
    if model is None:
        return []
    results = model.predict(source=bgr, conf=conf, imgsz=imgsz, verbose=False)
    if not results:
        return []
    r = results[0]
    if r.boxes is None:
        return []
    boxes = r.boxes.xyxy.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int)
    scr = r.boxes.conf.cpu().numpy()
    names = r.names if hasattr(r, "names") else {}
    out = []
    for i, (b, c, s) in enumerate(zip(boxes, cls, scr)):
        x1, y1, x2, y2 = [float(v) for v in b.tolist()]
        out.append(
            {
                "id": i,
                "bbox_xyxy": [x1, y1, x2, y2],
                "class_id": int(c),
                "class_name": str(names.get(int(c), "object")) if isinstance(names, dict) else str(c),
                "score": float(s),
            }
        )
    return out


def pixel_to_enu(u: float, v: float, cx: float, cy: float, gsd: float, yaw_deg: float) -> tuple[float, float]:
    du = u - cx
    dv = v - cy
    east0 = du * gsd
    north0 = -dv * gsd
    psi = math.radians(yaw_deg)
    east = east0 * math.cos(psi) + north0 * math.sin(psi)
    north = -east0 * math.sin(psi) + north0 * math.cos(psi)
    return east, north


def attach_geodetections(
    detections: list[dict[str, Any]],
    lat: float,
    lon: float,
    yaw_deg: float,
    alt_m: float,
    img_w: int,
    img_h: int,
    focal_px: float,
) -> None:
    if img_w <= 0 or img_h <= 0:
        return
    # Approximate GSD from pinhole relation with sensor width in pixels.
    gsd = alt_m / max(1e-6, focal_px)
    cx = img_w / 2.0
    cy = img_h / 2.0
    for d in detections:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        u = (x1 + x2) * 0.5
        v = (y1 + y2) * 0.5
        e, n = pixel_to_enu(u, v, cx, cy, gsd, yaw_deg)
        plat, plon = enu_to_latlon(lat, lon, e, n)
        d["latitude_deg"] = float(plat)
        d["longitude_deg"] = float(plon)


def run_monitor_loop(
    socketio: SocketIO,
    args: argparse.Namespace,
    stop_flag: dict[str, bool],
) -> None:
    try:
        airsim = _try_import_airsim()
        client = airsim.MultirotorClient(ip=args.airsim_ip)
        client.confirmConnection()
    except Exception as exc:  # noqa: BLE001
        msg = f"AirSim unavailable ({exc}). Falling back to mock mission mode."
        socketio.emit("monitor_error", {"message": msg}, namespace="/monitor")
        socketio.emit("monitor_error", {"message": msg})
        run_mock_loop(socketio, args, stop_flag)
        return

    yolo_model = _try_import_yolo(args.model) if args.model else None
    state = MonitorState(last_lat=args.fallback_lat, last_lon=args.fallback_lon, last_alt=0.0)
    mission = make_geo_mission(args)
    last_sent_idx = -1

    while not stop_flag.get("stop", False):
        try:
            if mission is not None:
                wp = mission.current()
                if wp is not None:
                    # Only send a new command when target index changes.
                    if mission.index != last_sent_idx:
                        client.moveToGPSAsync(
                            latitude=wp.latitude_deg,
                            longitude=wp.longitude_deg,
                            altitude=wp.altitude_m,
                            velocity=max(0.5, float(args.mission_speed_ms)),
                        )
                        last_sent_idx = mission.index
            ms = client.getMultirotorState()
            gps = ms.gps_location
            lat = float(getattr(gps, "latitude", 0.0) or 0.0)
            lon = float(getattr(gps, "longitude", 0.0) or 0.0)
            alt = float(getattr(gps, "altitude", 0.0) or 0.0)

            # Fallback if AirSim scene has no georeferenced GPS.
            if abs(lat) < 1e-9 and abs(lon) < 1e-9:
                kin = ms.kinematics_estimated
                pos = kin.position
                north_m = float(pos.x_val)
                east_m = float(pos.y_val)
                lat, lon = enu_to_latlon(args.fallback_lat, args.fallback_lon, east_m, north_m)
                alt = -float(pos.z_val)

            yaw = float(airsim.to_eularian_angles(ms.kinematics_estimated.orientation)[2]) * 180.0 / math.pi

            responses = client.simGetImages(
                [airsim.ImageRequest(args.camera_name, airsim.ImageType.Scene, False, False)]
            )
            frame_data_url = ""
            dets: list[dict[str, Any]] = []
            if responses and responses[0].width > 0 and responses[0].height > 0:
                img1d = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
                bgr = img1d.reshape(responses[0].height, responses[0].width, 3)
                dets = extract_yolo_detections(yolo_model, bgr, conf=args.conf, imgsz=args.imgsz)
                attach_geodetections(
                    dets,
                    lat=lat,
                    lon=lon,
                    yaw_deg=yaw,
                    alt_m=max(1.0, alt),
                    img_w=int(responses[0].width),
                    img_h=int(responses[0].height),
                    focal_px=float(args.focal_px),
                )
                for d in dets:
                    x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        bgr,
                        f'{d["class_name"]} {d["score"]:.2f}',
                        (x1, max(10, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                frame_data_url = bgr_to_jpeg_data_url(bgr, quality=75)

            state.last_lat, state.last_lon, state.last_alt = lat, lon, alt
            state.frame_count += 1
            advanced = False
            if mission is not None:
                advanced = mission.mark_if_arrived(lat, lon)
                if advanced:
                    last_sent_idx = -1
            payload = {
                "ts": time.time(),
                "frame_id": state.frame_count,
                "telemetry": {
                    "lat": lat,
                    "lon": lon,
                    "alt_m": alt,
                    "yaw_deg": yaw,
                    "vel_ms": float(ms.kinematics_estimated.linear_velocity.get_length()),
                },
                "detections": dets,
                "frame_jpeg_data_url": frame_data_url if args.stream_frames else "",
            }
            if mission is not None:
                cur = mission.current()
                payload["mission"] = {
                    "active": True,
                    "completed": mission.completed,
                    "loop": mission.loop,
                    "current_index": int(mission.index),
                    "total_waypoints": int(len(mission.waypoints)),
                    "advanced": bool(advanced),
                    "current_waypoint": (
                        {
                            "latitude_deg": float(cur.latitude_deg),
                            "longitude_deg": float(cur.longitude_deg),
                            "altitude_m": float(cur.altitude_m),
                        }
                        if cur is not None
                        else None
                    ),
                }
            socketio.emit("telemetry_update", payload, namespace="/monitor")
            socketio.emit("telemetry_update", payload)

            if args.log_jsonl:
                with Path(args.log_jsonl).expanduser().resolve().open("a", encoding="utf-8") as f:
                    f.write(json.dumps(payload) + "\n")
        except Exception as exc:  # noqa: BLE001
            socketio.emit("monitor_error", {"message": str(exc)}, namespace="/monitor")
            socketio.emit("monitor_error", {"message": str(exc)})
        time.sleep(max(0.02, 1.0 / max(1.0, args.hz)))


def run_mock_loop(
    socketio: SocketIO,
    args: argparse.Namespace,
    stop_flag: dict[str, bool],
) -> None:
    t = 0.0
    frame_id = 0
    lat0 = args.fallback_lat
    lon0 = args.fallback_lon
    mission = make_geo_mission(args)
    east = 0.0
    north = 0.0
    alt = 25.0
    yaw = 0.0
    vel = 0.0
    r_m = 35.0
    while not stop_flag.get("stop", False):
        dt = max(0.02, 1.0 / max(1.0, args.hz))
        if mission is not None and not mission.completed:
            wp = mission.current()
            if wp is not None:
                target_e, target_n = latlon_to_enu(lat0, lon0, wp.latitude_deg, wp.longitude_deg)
                de = target_e - east
                dn = target_n - north
                dist = max(1e-6, math.hypot(de, dn))
                step = min(dist, max(0.5, float(args.mission_speed_ms)) * dt)
                east += de / dist * step
                north += dn / dist * step
                vel = step / dt
                alt = float(wp.altitude_m)
                yaw = (math.degrees(math.atan2(de, dn)) + 360.0) % 360.0
                lat, lon = enu_to_latlon(lat0, lon0, east, north)
                mission.mark_if_arrived(lat, lon)
            else:
                lat, lon = enu_to_latlon(lat0, lon0, east, north)
                vel = 0.0
        else:
            # Default simple circular patrol around fallback anchor.
            east = r_m * math.cos(t)
            north = r_m * math.sin(t)
            lat, lon = enu_to_latlon(lat0, lon0, east, north)
            yaw = (math.degrees(t) + 90.0) % 360.0
            alt = 25.0 + 3.0 * math.sin(0.4 * t)
            vel = r_m * max(1.0, args.hz) * 0.017
        frame_id += 1
        mock_dets: list[dict[str, Any]] = []
        if args.mock_emit_detections:
            # Synthetic palm detection point near drone for end-to-end pipeline testing.
            east_j = 2.0 * math.cos(0.7 * t)
            north_j = 2.0 * math.sin(0.7 * t)
            dlat, dlon = enu_to_latlon(lat, lon, east_j, north_j)
            mock_dets = [
                {
                    "id": 0,
                    "bbox_xyxy": [420.0, 260.0, 560.0, 420.0],
                    "class_id": 0,
                    "class_name": "palm_tree",
                    "score": 0.91,
                    "latitude_deg": float(dlat),
                    "longitude_deg": float(dlon),
                }
            ]
        payload = {
            "ts": time.time(),
            "frame_id": frame_id,
            "telemetry": {
                "lat": lat,
                "lon": lon,
                "alt_m": alt,
                "yaw_deg": yaw,
                "vel_ms": vel,
            },
            "detections": mock_dets,
            "frame_jpeg_data_url": "",
        }
        if mission is not None:
            cur = mission.current()
            payload["mission"] = {
                "active": True,
                "completed": mission.completed,
                "loop": mission.loop,
                "current_index": int(mission.index),
                "total_waypoints": int(len(mission.waypoints)),
                "current_waypoint": (
                    {
                        "latitude_deg": float(cur.latitude_deg),
                        "longitude_deg": float(cur.longitude_deg),
                        "altitude_m": float(cur.altitude_m),
                    }
                    if cur is not None
                    else None
                ),
            }
        socketio.emit("telemetry_update", payload, namespace="/monitor")
        socketio.emit("telemetry_update", payload)
        if args.log_jsonl:
            with Path(args.log_jsonl).expanduser().resolve().open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        t += 0.08
        time.sleep(dt)


def run_replay_loop(
    socketio: SocketIO,
    args: argparse.Namespace,
    stop_flag: dict[str, bool],
) -> None:
    path = Path(args.replay_jsonl).expanduser().resolve()
    if not path.is_file():
        socketio.emit("monitor_error", {"message": f"Replay file not found: {path}"})
        return
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    idx = 0
    while not stop_flag.get("stop", False):
        if not lines:
            time.sleep(0.5)
            continue
        if idx >= len(lines):
            if args.replay_loop:
                idx = 0
            else:
                break
        try:
            payload = json.loads(lines[idx])
            payload["replay"] = True
            socketio.emit("telemetry_update", payload, namespace="/monitor")
            socketio.emit("telemetry_update", payload)
        except Exception as exc:  # noqa: BLE001
            socketio.emit("monitor_error", {"message": f"Replay parse error: {exc}"})
        idx += 1
        time.sleep(max(0.02, 1.0 / max(1.0, args.hz)))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AirSim + Cesium monitoring backend.")
    p.add_argument("--host", default="0.0.0.0", type=str)
    p.add_argument("--port", default=8088, type=int)
    p.add_argument("--airsim-ip", default="127.0.0.1", type=str)
    p.add_argument("--mock", action="store_true", help="Run synthetic telemetry mode without AirSim/Unreal.")
    p.add_argument("--camera-name", default="0", type=str, help="AirSim camera id/name.")
    p.add_argument("--hz", default=5.0, type=float, help="Telemetry/image update rate.")
    p.add_argument("--stream-frames", action="store_true", help="Include JPEG frames in stream.")
    p.add_argument("--model", default="", type=str, help="Optional YOLO model path for detections.")
    p.add_argument("--conf", default=0.35, type=float, help="Detection confidence.")
    p.add_argument("--imgsz", default=960, type=int, help="YOLO inference size.")
    p.add_argument("--fallback-lat", default=24.4657001952, type=float, help="Used when GPS is unavailable in AirSim.")
    p.add_argument("--fallback-lon", default=55.3514409827, type=float, help="Used when GPS is unavailable in AirSim.")
    p.add_argument("--log-jsonl", default="", type=str, help="Optional path to append telemetry+detection JSONL.")
    p.add_argument("--focal-px", default=900.0, type=float, help="Approx focal length in pixels for geodetection projection.")
    p.add_argument("--replay-jsonl", default="", type=str, help="Replay mode: stream telemetry/detections from JSONL file.")
    p.add_argument("--replay-loop", action="store_true", help="Loop replay JSONL when end is reached.")
    p.add_argument(
        "--mission-geojson",
        default="",
        type=str,
        help="Optional GeoJSON (Point/LineString/FeatureCollection) waypoint mission.",
    )
    p.add_argument("--mission-speed-ms", default=5.0, type=float, help="Mission target speed in m/s.")
    p.add_argument("--mission-arrival-m", default=3.0, type=float, help="Arrival radius in meters.")
    p.add_argument("--mission-loop", action="store_true", help="Loop mission waypoints when the last waypoint is reached.")
    p.add_argument(
        "--mock-emit-detections",
        action="store_true",
        help="In mock mode, emit synthetic palm detections with lat/lon for pipeline testing.",
    )
    return p.parse_args()


def make_geo_mission(args: argparse.Namespace) -> GeoMission | None:
    if not args.mission_geojson.strip():
        return None
    path = Path(args.mission_geojson).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mission GeoJSON not found: {path}")
    waypoints = load_geojson_waypoints(path, default_alt=25.0)
    return GeoMission(waypoints=waypoints, arrival_m=args.mission_arrival_m, loop=args.mission_loop)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    app = Flask(__name__, template_folder=str(root / "web"))
    app.config["SECRET_KEY"] = "airsim-cs-monitor"
    socketio = SocketIO(
        app,
        cors_allowed_origins="*",
        async_mode="threading",
        logger=False,
        engineio_logger=False,
        manage_session=False,
    )

    stop_flag = {"stop": False}

    @app.route("/")
    def index() -> str:
        return render_template("index.html", title="AirSim + Cesium Monitor")

    @app.route("/assets/<path:filename>")
    def assets(filename: str):
        # Serve local files from web/ (e.g. GLB models).
        return send_from_directory(str(root / "web"), filename)

    @app.route("/assets_index")
    def assets_index():
        web_root = root / "web"
        models_root = web_root / "models"

        def _files(p: Path):
            if not p.exists() or not p.is_dir():
                return []
            return sorted([x.name for x in p.iterdir() if x.is_file()])

        return jsonify(
            {
                "web_dir": str(web_root),
                "models_dir": str(models_root),
                "web_files": _files(web_root),
                "model_files": _files(models_root),
            }
        )

    @socketio.on("connect", namespace="/monitor")
    def on_connect() -> None:
        socketio.emit("monitor_info", {"message": "connected"}, namespace="/monitor")

    @socketio.on("connect")
    def on_connect_root() -> None:
        socketio.emit("monitor_info", {"message": "connected"})

    if args.replay_jsonl.strip():
        target = run_replay_loop
    else:
        target = run_mock_loop if args.mock else run_monitor_loop
    worker = threading.Thread(target=target, args=(socketio, args, stop_flag), daemon=True)
    worker.start()
    try:
        socketio.run(app, host=args.host, port=args.port, allow_unsafe_werkzeug=True)
    finally:
        stop_flag["stop"] = True
        worker.join(timeout=2.0)


if __name__ == "__main__":
    main()

