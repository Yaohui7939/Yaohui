#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_carla_v3_fix.py — Robust CARLA data collector (fixed)
Fixes:
- args.connect_timeout name (was mistakenly used as args.connect-timeout)
- frames_per_seg format placeholder
- safer actor listing (ActorList -> list) to allow concatenation
- extra logging & flush
"""
import os, sys, time, argparse, json, random, traceback
from pathlib import Path

def log(msg):
    print(msg, flush=True)

try:
    import carla
except Exception as e:
    print("ERROR: import carla failed ->", repr(e), file=sys.stderr, flush=True)
    sys.exit(1)

import numpy as np
import math

# ---- small utils (inline) ----
def transform_to_matrix(transform):
    loc = transform.location
    rot = transform.rotation
    cy, sy = math.cos(math.radians(rot.yaw)), math.sin(math.radians(rot.yaw))
    cp, sp = math.cos(math.radians(rot.pitch)), math.sin(math.radians(rot.pitch))
    cr, sr = math.cos(math.radians(rot.roll)), math.sin(math.radians(rot.roll))
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ]
    ], dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = R
    T[:3, 3] = np.array([loc.x, loc.y, loc.z], dtype=np.float32)
    return T

def world_to_sensor(points_world, sensor_T_world):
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
    yaw = math.atan2(main[1], main[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw)],
                  [math.sin(yaw),  math.cos(yaw)]], dtype=np.float32)
    proj = (pts - mu) @ R
    dx = proj[:,0].max() - proj[:,0].min()
    dy = proj[:,1].max() - proj[:,1].min()
    zmin, zmax = corners_lidar[:,2].min(), corners_lidar[:,2].max()
    dz = zmax - zmin
    cz = 0.5 * (zmin + zmax)
    if dy > dx:
        dx, dy = dy, dx
        yaw += math.pi/2
    yaw = (yaw + math.pi) % (2*math.pi) - math.pi
    return np.array([mu[0], mu[1], cz, dx, dy, dz, yaw], dtype=np.float32)

WEATHERS = [
    ("clear","light", dict(cloudiness=10.0, precipitation=0.0, fog_density=0.0, sun_altitude_angle=45.0)),
    ("rain","heavy", dict(precipitation=80.0, wetness=80.0, cloudiness=90.0, sun_altitude_angle=30.0)),
]

def set_weather(world, params):
    w = world.get_weather()
    for k,v in params.items():
        if hasattr(w, k): setattr(w, k, v)
    world.set_weather(w)

def obtain_world(client, desired_map, use_current, connect_timeout):
    client.set_timeout(connect_timeout)
    w = client.get_world()
    cur = None
    try:
        cur = w.get_map().name
    except Exception:
        cur = None
    log(f"[1] Current map: {cur}")
    if use_current:
        log("[1] Using CURRENT world (skip load_world)")
        return w
    if desired_map and cur and cur.endswith(desired_map):
        log("[1] Desired map already loaded, no need to load_world()")
        return w
    # Else try to load with retries
    touts = [connect_timeout, max(30.0, connect_timeout), 60.0]
    for i, t in enumerate(touts, 1):
        try:
            log(f"[1] Loading world: {desired_map} (attempt {i}, timeout={t}s)")
            client.set_timeout(t)
            w2 = client.load_world(desired_map)
            time.sleep(0.2)
            name2 = w2.get_map().name if w2 and w2.get_map() else None
            log(f"[1] Loaded map: {name2}")
            return w2
        except Exception as e:
            log(f"[warn] load_world attempt {i} failed: {e!r}")
            time.sleep(0.5)
    raise RuntimeError("load_world failed after retries")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST","127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT","2000")))
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--use-current-world", action="store_true", help="Use the currently loaded world; skip load_world()")
    ap.add_argument("--connect-timeout", type=float, default=30.0, help="Connection/load timeout (seconds)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--frames-per-seg", type=int, default=10)
    ap.add_argument("--sample-every", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--no-autopilot", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)

    log(f"[0] Connecting to CARLA {args.host}:{args.port} ... (timeout={args.connect_timeout}s)")
    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(args.connect_timeout)
        sv = client.get_server_version()
        log(f"[0] Server version: {sv}")
    except Exception as e:
        log(f"[ERR] connect failed: {e!r}"); sys.exit(2)

    try:
        world = obtain_world(client, args.town, args.use_current_world, args.connect_timeout)
    except Exception as e:
        log(f"[ERR] obtain_world failed: {e!r}")
        sys.exit(3)

    # Sync settings
    log("[2] Setting synchronous mode ...")
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0/float(args.fps)
    world.apply_settings(settings)

    tm = client.get_trafficmanager()
    try:
        tm.set_synchronous_mode(True)
    except Exception:
        pass
    log(f"[2] TrafficManager port={tm.get_port()}, sync=True")

    # Spawn ego + lidar
    log("[3] Spawning ego & LiDAR ...")
    bp = world.get_blueprint_library()
    v_bps = bp.filter("vehicle.*")
    spawns = world.get_map().get_spawn_points()
    vehicle = world.try_spawn_actor(random.choice(v_bps), random.choice(spawns)) or world.try_spawn_actor(random.choice(v_bps), spawns[0])
    if vehicle is None:
        log("[ERR] spawn vehicle failed"); sys.exit(4)

    lidar_bp = bp.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", "70.0")
    lidar_bp.set_attribute("rotation_frequency", str(float(args.fps)))
    lidar_bp.set_attribute("channels", "64")
    lidar_bp.set_attribute("points_per_second", str(int(64*2000)))
    lidar_bp.set_attribute("upper_fov", "10.0")
    lidar_bp.set_attribute("lower_fov", "-30.0")
    lidar_bp.set_attribute("noise_stddev", "0.02")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(x=0.0,y=0.0,z=2.2)), attach_to=vehicle)
    log(f"[3] Spawned vehicle id={vehicle.id}, lidar id={lidar.id}")

    if not args.no_autopilot:
        try:
            vehicle.set_autopilot(True, tm.get_port())
        except TypeError:
            vehicle.set_autopilot(True)
        log("[3] Ego autopilot enabled")

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    meta = open(out_root/"meta.jsonl", "a", encoding="utf-8")

    lidar_last = {"frame": None, "pts": None}
    def lidar_cb(pc):
        pts = np.frombuffer(pc.raw_data, dtype=np.float32).reshape(-1,4)
        lidar_last["frame"] = pc.frame
        lidar_last["pts"] = pts
    lidar.listen(lidar_cb)

    try:
        for wname, inten, params in WEATHERS:
            log(f"[4] Applying weather: {wname}/{inten} -> {params}")
            set_weather(world, params)
            # warm up and wait for lidar
            got = False
            for _ in range(80):
                world.tick()
                if lidar_last["pts"] is not None:
                    got = True; break
            if not got:
                log("[ERR] no LiDAR data after warmup"); break

            map_name = world.get_map().name.split('/')[-1] if world.get_map() else "UnknownMap"
            scene = f"{map_name}_{wname}_{inten}_{int(time.time())%100000}"
            out_dir = out_root / scene
            out_dir.mkdir(parents=True, exist_ok=True)
            log(f"[4] Collecting -> {out_dir}  frames={args.frames_per_seg}, sample_every={args.sample_every}")

            frame_idx = 0
            for f in range(args.frames_per_seg):
                world.tick()
                if f % args.sample_every != 0:
                    continue
                pts = lidar_last["pts"]
                if pts is None:
                    continue
                pts_lidar = np.concatenate([carla_to_lidar_left_handed(pts[:,:3]), pts[:,3:4]], axis=1)

                # GT
                gts, names = [], []
                vehs = list(world.get_actors().filter("vehicle.*"))
                peds = list(world.get_actors().filter("walker.pedestrian*"))
                for a in vehs + peds:
                    if a.id == vehicle.id:
                        continue
                    corners_w = (transform_to_matrix(a.get_transform()) @ np.hstack([carla_bbox_corners(a), np.ones((8,1),dtype=np.float32)]).T).T[:, :3]
                    corners_s = world_to_sensor(corners_w, transform_to_matrix(lidar.get_transform()))
                    corners_s[:,1] = -corners_s[:,1]
                    box7 = corners_to_box_lidar(corners_s)
                    if not np.isfinite(box7).all():
                        continue
                    cls = "Car" if a.type_id.startswith("vehicle.") else "Pedestrian"
                    gts.append(box7.tolist()); names.append(cls)

                fid = f"{frame_idx:06d}"
                (out_dir / f"{fid}.bin").write_bytes(pts_lidar.astype(np.float32).tobytes())
                rec = {"scene_id": out_dir.name, "frame_id": fid, "town": map_name, "weather": wname, "intensity": inten, "gt_boxes_lidar": gts, "names": names}
                (out_dir / f"{fid}.json").write_text(json.dumps(rec, ensure_ascii=False))
                meta.write(json.dumps(rec, ensure_ascii=False) + "\n"); meta.flush()
                frame_idx += 1
                if frame_idx % 5 == 0:
                    log(f"[4] wrote {frame_idx} frames ...")
            log(f"[4] segment done: {frame_idx} frames")
        log("[OK] Done.")
    except Exception as e:
        log("[EXC] " + repr(e)); traceback.print_exc()
    finally:
        try:
            lidar.stop()
        except Exception:
            pass
        try:
            vehicle.destroy()
        except Exception:
            pass
        try:
            s = world.get_settings()
            s.synchronous_mode = False
            world.apply_settings(s)
        except Exception:
            pass
        meta.close()

if __name__ == "__main__":
    main()
