#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_carla_v2.py — Debug-friendly CARLA data collector (synchronous)
- Verbose logging
- Safer connections & timeouts
- Traffic Manager sync + ego autopilot (optional)
- Early prints so你能看到卡在何处
"""
import os, sys, time, argparse, json, random, traceback
from pathlib import Path

# Unbuffered prints helper
def log(msg):
    print(msg, flush=True)

try:
    import carla
except Exception as e:
    print("ERROR: import carla failed ->", repr(e), file=sys.stderr, flush=True)
    sys.exit(1)

import numpy as np

# ---- small utils (inline) ----
def transform_to_matrix(transform):
    import math, numpy as np
    loc = transform.location
    rot = transform.rotation
    cy, sy = math.cos(math.radians(rot.yaw)), math.sin(math.radians(rot.yaw))
    cp, sp = math.cos(math.radians(rot.pitch)), math.sin(math.radians(rot.pitch))
    cr, sr = math.cos(math.radians(rot.roll)), math.sin(math.radians(rot.roll))
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ]
    ])
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = R.astype(np.float32)
    T[:3, 3] = np.array([loc.x, loc.y, loc.z], dtype=np.float32)
    return T

def world_to_sensor(points_world, sensor_T_world):
    import numpy as np
    world_T_sensor = np.linalg.inv(sensor_T_world)
    pts_h = np.concatenate([points_world, np.ones((points_world.shape[0],1), dtype=np.float32)], axis=1)
    pts = (world_T_sensor @ pts_h.T).T[:, :3]
    return pts

def carla_bbox_corners(actor):
    bb = actor.bounding_box
    ex, ey, ez = bb.extent.x, bb.extent.y, bb.extent.z
    corners = np.array([[ ex,  ey,  ez],
                        [ ex, -ey,  ez],
                        [-ex, -ey,  ez],
                        [-ex,  ey,  ez],
                        [ ex,  ey, -ez],
                        [ ex, -ey, -ez],
                        [-ex, -ey, -ez],
                        [-ex,  ey, -ez]], dtype=np.float32)
    corners += np.array([[bb.location.x, bb.location.y, bb.location.z]], dtype=np.float32)
    return corners

def carla_to_lidar_left_handed(pts_xyz):
    pts2 = pts_xyz.copy()
    pts2[:,1] = -pts2[:,1]
    return pts2

def corners_to_box_lidar(corners_lidar):
    pts = corners_lidar[:, :2]
    mu = pts.mean(0)
    C = np.cov((pts - mu).T)
    w, V = np.linalg.eigh(C)
    main = V[:, 1]
    yaw = np.arctan2(main[1], main[0])
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]], dtype=np.float32)
    proj = (pts - mu) @ R
    dx = proj[:,0].max() - proj[:,0].min()
    dy = proj[:,1].max() - proj[:,1].min()
    zmin, zmax = corners_lidar[:,2].min(), corners_lidar[:,2].max()
    dz = zmax - zmin
    cz = 0.5 * (zmin + zmax)
    if dy > dx:
        dx, dy = dy, dx
        yaw += np.pi/2
    yaw = (yaw + np.pi) % (2*np.pi) - np.pi
    return np.array([mu[0], mu[1], cz, dx, dy, dz, yaw], dtype=np.float32)

WEATHERS = [
    ("clear","light", dict(cloudiness=10.0, precipitation=0.0, fog_density=0.0, sun_altitude_angle=45.0)),
]

def set_weather(world, params):
    w = world.get_weather()
    for k,v in params.items():
        if hasattr(w, k): setattr(w, k, v)
    world.set_weather(w)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST","127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT","2000")))
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--frames-per-seg", type=int, default=10)
    ap.add_argument("--sample-every", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--no-autopilot", action="store_true", help="不启用 ego autopilot")
    args = ap.parse_args()

    random.seed(args.seed)

    log(f"[0] Connecting to CARLA {args.host}:{args.port} ...")
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(5.0)
        sv = client.get_server_version()
        log(f"[0] Server version: {sv}")
    except Exception as e:
        log(f"[ERR] connect/load failed: {e!r}")
        sys.exit(2)

    log(f"[1] Loading world: {args.town}")
    world = client.load_world(args.town)
    bp = world.get_blueprint_library()
    log("[1] World loaded. Setting synchronous mode ...")
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0/float(args.fps)
    world.apply_settings(settings)

    # TrafficManager sync
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    log(f"[1] TrafficManager port={tm.get_port()}, sync=True")

    # Spawn ego + LiDAR
    log("[2] Spawning ego & LiDAR ...")
    vehicle_bp = random.choice(bp.filter("vehicle.*"))
    spawn_points = world.get_map().get_spawn_points()
    vehicle = world.try_spawn_actor(vehicle_bp, random.choice(spawn_points)) or world.try_spawn_actor(vehicle_bp, spawn_points[0])
    if vehicle is None:
        log("[ERR] spawn vehicle failed")
        sys.exit(3)
    lidar_bp = bp.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", "70.0")
    lidar_bp.set_attribute("rotation_frequency", str(float(args.fps)))
    lidar_bp.set_attribute("channels", "64")
    lidar_bp.set_attribute("points_per_second", str(int(64*2000)))
    lidar_bp.set_attribute("upper_fov", "10.0")
    lidar_bp.set_attribute("lower_fov", "-30.0")
    lidar_bp.set_attribute("noise_stddev", "0.02")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(x=0.0,y=0.0,z=2.2)), attach_to=vehicle)
    log(f"[2] Spawned vehicle id={vehicle.id}, lidar id={lidar.id}")

    if not args.no_autopilot:
        vehicle.set_autopilot(True, tm.get_port())
        log("[2] Ego autopilot enabled")

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    meta = open(out_root/"meta.jsonl", "a", encoding="utf-8")

    lidar_last = {"frame": None, "pts": None}
    def lidar_cb(pc):
        import numpy as np
        pts = np.frombuffer(pc.raw_data, dtype=np.float32).reshape(-1,4)
        lidar_last["frame"] = pc.frame
        lidar_last["pts"] = pts
    lidar.listen(lidar_cb)

    try:
        for wname, inten, params in WEATHERS:
            log(f"[3] Applying weather: {wname}/{inten} -> {params}")
            set_weather(world, params)
            world.tick()
            scene = f"{args.town}_{wname}_{inten}_{int(time.time())%100000}"
            out_dir = out_root / scene
            out_dir.mkdir(parents=True, exist_ok=True)
            log(f"[3] Collecting segment to {out_dir} ... frames={args.frames_per_seg}, sample_every={args.sample_every}")
            sensor_T_world = None
            frame_idx = 0
            # wait first lidar sample
            for _ in range(50):
                world.tick()
                if lidar_last["pts"] is not None:
                    break
            if lidar_last["pts"] is None:
                log("[ERR] no LiDAR data after warmup ticks"); break

            for f in range(args.frames_per_seg):
                world.tick()
                if f % args.sample_every != 0: 
                    continue
                pts = lidar_last["pts"]
                if pts is None: 
                    log("[WARN] lidar buffer empty"); continue
                pts_lidar = np.concatenate([carla_to_lidar_left_handed(pts[:,:3]), pts[:,3:4]], axis=1)

                if sensor_T_world is None:
                    sensor_T_world = transform_to_matrix(lidar.get_transform())

                # simple GT extraction
                gts = []
                names = []
                actors = world.get_actors().filter("vehicle.*") + world.get_actors().filter("walker.pedestrian*")
                for a in actors:
                    if a.id == vehicle.id: 
                        continue
                    corners_w = (transform_to_matrix(a.get_transform()) @ np.hstack([carla_bbox_corners(a), np.ones((8,1),dtype=np.float32)]).T).T[:, :3]
                    corners_s = world_to_sensor(corners_w, transform_to_matrix(lidar.get_transform()))
                    corners_s[:,1] = -corners_s[:,1]
                    box7 = corners_to_box_lidar(corners_s)
                    if not np.isfinite(box7).all(): 
                        continue
                    # naive class map
                    cls = "Car" if a.type_id.startswith("vehicle.") else "Pedestrian" if a.type_id.startswith("walker.pedestrian") else None
                    if cls is None: 
                        continue
                    gts.append(box7.tolist()); names.append(cls)

                # write files
                fid = f"{frame_idx:06d}"
                (out_dir / f"{fid}.bin").write_bytes(pts_lidar.astype(np.float32).tobytes())
                rec = {"scene_id": out_dir.name, "frame_id": fid, "town": args.town, "weather": wname, "intensity": inten, "gt_boxes_lidar": gts, "names": names}
                (out_dir / f"{fid}.json").write_text(json.dumps(rec, ensure_ascii=False))
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n")
                meta.flush()
                frame_idx += 1
                if frame_idx % 5 == 0:
                    log(f"[3] wrote {frame_idx} frames ...")

            log(f"[3] Segment done: {frame_idx} frames")

        log("[OK] Done.")
    except Exception as e:
        log("[EXC] " + repr(e))
        traceback.print_exc()
    finally:
        meta.close()
        lidar.stop()
        try:
            vehicle.destroy()
        except: pass
        try:
            lidar.destroy()
        except: pass
        # restore async if needed
        s = world.get_settings()
        s.synchronous_mode = False
        world.apply_settings(s)

if __name__ == "__main__":
    main()
