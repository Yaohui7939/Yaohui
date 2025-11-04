#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_carla_v4.py — CARLA data collector (full weather profiles + traffic spawn)
- Uses current world by default (skip load_world unless --town is different and --force-load)
- Spawns vehicles & walkers (configurable), enables autopilot via Traffic Manager
- Synchronous mode; waits for LiDAR warmup; detailed logs
- Weather profiles: clear/rain/fog/night × light/heavy
- Sampling control: --frames-per-seg, --segments-per-cond, --sample-every
- Outputs per-frame .bin (xyzi) + .json (gt_boxes_lidar + names) + meta.jsonl
"""
import os, sys, time, argparse, json, random, traceback
from pathlib import Path
import numpy as np
import math

def log(msg): print(msg, flush=True)

try:
    import carla
except Exception as e:
    print("ERROR: import carla failed ->", repr(e), file=sys.stderr, flush=True); sys.exit(1)

WEATHERS = [
    ("clear", "light", dict(cloudiness=10.0, precipitation=0.0, fog_density=0.0, sun_altitude_angle=45.0)),
    ("clear", "heavy", dict(cloudiness=20.0, precipitation=0.0, fog_density=0.0, sun_altitude_angle=80.0)),
    ("rain",  "light", dict(precipitation=30.0, wetness=30.0, cloudiness=60.0, sun_altitude_angle=40.0)),
    ("rain",  "heavy", dict(precipitation=80.0, wetness=80.0, cloudiness=90.0, sun_altitude_angle=30.0)),
    ("fog",   "light", dict(fog_density=30.0, fog_distance=30.0, cloudiness=20.0, sun_altitude_angle=50.0)),
    ("fog",   "heavy", dict(fog_density=80.0, fog_distance=10.0, cloudiness=60.0, sun_altitude_angle=20.0)),
    ("night", "light", dict(cloudiness=10.0, precipitation=0.0, fog_density=0.0, sun_altitude_angle=-10.0)),
    ("night", "heavy", dict(cloudiness=80.0, precipitation=0.0, fog_density=20.0, sun_altitude_angle=-45.0)),
]

def transform_to_matrix(transform):
    loc = transform.location; rot = transform.rotation
    cy, sy = math.cos(math.radians(rot.yaw)), math.sin(math.radians(rot.yaw))
    cp, sp = math.cos(math.radians(rot.pitch)), math.sin(math.radians(rot.pitch))
    cr, sr = math.cos(math.radians(rot.roll)), math.sin(math.radians(rot.roll))
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ]
    ], dtype=np.float32)
    T = np.eye(4, dtype=np.float32); T[:3,:3] = R; T[:3,3] = np.array([loc.x,loc.y,loc.z], dtype=np.float32)
    return T

def world_to_sensor(points_world, sensor_T_world):
    world_T_sensor = np.linalg.inv(sensor_T_world)
    pts_h = np.concatenate([points_world, np.ones((points_world.shape[0],1), dtype=np.float32)], axis=1)
    return (world_T_sensor @ pts_h.T).T[:, :3]

def carla_bbox_corners(actor):
    bb = actor.bounding_box; ex,ey,ez = bb.extent.x, bb.extent.y, bb.extent.z
    corners = np.array([[ ex,  ey,  ez],[ ex, -ey,  ez],[-ex, -ey,  ez],[-ex,  ey,  ez],
                        [ ex,  ey, -ez],[ ex, -ey, -ez],[-ex, -ey, -ez],[-ex,  ey, -ez]], dtype=np.float32)
    corners += np.array([[bb.location.x, bb.location.y, bb.location.z]], dtype=np.float32)
    return corners

def carla_to_lidar_left_handed(xyz):
    out = xyz.copy(); out[:,1] = -out[:,1]; return out

def corners_to_box_lidar(corners_lidar):
    pts = corners_lidar[:, :2]; mu = pts.mean(0); C = np.cov((pts - mu).T)
    w, V = np.linalg.eigh(C); main = V[:, 1]
    yaw = math.atan2(main[1], main[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw)],[math.sin(yaw), math.cos(yaw)]], dtype=np.float32)
    proj = (pts - mu) @ R
    dx = proj[:,0].max() - proj[:,0].min(); dy = proj[:,1].max() - proj[:,1].min()
    zmin, zmax = corners_lidar[:,2].min(), corners_lidar[:,2].max(); dz = zmax - zmin; cz = 0.5 * (zmin + zmax)
    if dy > dx: dx, dy = dy, dx; yaw += math.pi/2
    yaw = (yaw + math.pi) % (2*math.pi) - math.pi
    return np.array([mu[0], mu[1], cz, dx, dy, dz, yaw], dtype=np.float32)

def set_weather(world, params):
    w = world.get_weather()
    for k,v in params.items():
        if hasattr(w, k): setattr(w, k, v)
    world.set_weather(w)

def spawn_traffic(world, bp, tm, vehicles, walkers, seed):
    random.seed(seed)
    v_bps = bp.filter("vehicle.*")
    spawns = world.get_map().get_spawn_points()
    veh_actors = []
    for idx in range(min(vehicles, len(spawns))):
        a = world.try_spawn_actor(random.choice(v_bps), spawns[idx])
        if a: 
            a.set_autopilot(True, tm.get_port())
            veh_actors.append(a)
    w_bps = bp.filter("walker.pedestrian.*")
    ped_actors = []
    for _ in range(walkers):
        loc = carla.Location(x=random.uniform(-120,120), y=random.uniform(-120,120), z=0.5)
        a = world.try_spawn_actor(random.choice(w_bps), carla.Transform(loc))
        if a:
            ped_actors.append(a)
    log(f"[traffic] spawned: vehicles={len(veh_actors)} walkers={len(ped_actors)}")
    return veh_actors + ped_actors

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST","127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT","2000")))
    ap.add_argument("--town", default="Town10HD_Opt")
    ap.add_argument("--force-load", action="store_true", help="force load_world(town) even if current matches")
    ap.add_argument("--connect-timeout", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--frames-per-seg", type=int, default=40)
    ap.add_argument("--segments-per-cond", type=int, default=5)
    ap.add_argument("--sample-every", type=int, default=3)
    ap.add_argument("--vehicles", type=int, default=40)
    ap.add_argument("--walkers", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--no-autopilot", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    log(f"[0] Connecting to CARLA {args.host}:{args.port} (timeout={args.connect_timeout}s)")
    client = carla.Client(args.host, args.port); client.set_timeout(args.connect_timeout)
    log(f"[0] Server: {client.get_server_version()}")
    world = client.get_world()
    cur_map = world.get_map().name if world and world.get_map() else None
    log(f"[1] Current map: {cur_map}")
    if args.force_load and (not cur_map or not cur_map.endswith(args.town)):
        log(f"[1] Loading world: {args.town}")
        world = client.load_world(args.town)

    # sync
    log("[2] Sync mode ON")
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 1.0/float(args.fps); world.apply_settings(s)
    tm = client.get_trafficmanager(); 
    try: tm.set_synchronous_mode(True)
    except: pass
    log(f"[2] TrafficManager port={tm.get_port()}, sync=True")

    bp = world.get_blueprint_library()

    # ego + lidar
    log("[3] Spawning ego & LiDAR ...")
    v_bps = bp.filter("vehicle.*"); spawns = world.get_map().get_spawn_points()
    vehicle = world.try_spawn_actor(random.choice(v_bps), random.choice(spawns)) or world.try_spawn_actor(random.choice(v_bps), spawns[0])
    if vehicle is None: log("[ERR] spawn ego failed"); sys.exit(4)
    lidar_bp = bp.find("sensor.lidar.ray_cast")
    lidar_bp.set_attribute("range", "70.0")
    lidar_bp.set_attribute("rotation_frequency", str(float(args.fps)))
    lidar_bp.set_attribute("channels", "64")
    lidar_bp.set_attribute("points_per_second", str(int(64*2000)))
    lidar_bp.set_attribute("upper_fov", "10.0")
    lidar_bp.set_attribute("lower_fov", "-30.0")
    lidar_bp.set_attribute("noise_stddev", "0.02")
    lidar = world.spawn_actor(lidar_bp, carla.Transform(carla.Location(x=0.0,y=0.0,z=2.2)), attach_to=vehicle)
    log(f"[3] Ego id={vehicle.id}  LiDAR id={lidar.id}")

    if not args.no_autopilot:
        try: vehicle.set_autopilot(True, tm.get_port())
        except TypeError: vehicle.set_autopilot(True)
        log("[3] Ego autopilot enabled")

    # traffic
    actors_extras = spawn_traffic(world, bp, tm, args.vehicles, args.walkers, args.seed)

    # lidar callback
    last = {"frame": None, "pts": None}
    def cb(pc):
        pts = np.frombuffer(pc.raw_data, dtype=np.float32).reshape(-1,4)
        last["frame"] = pc.frame; last["pts"] = pts
    lidar.listen(cb)

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    meta = open(out_root/"meta.jsonl", "a", encoding="utf-8")

    def collect_condition(weather_name, intensity, params):
        log(f"[4] Weather: {weather_name}/{intensity} -> {params}")
        # set weather
        w = world.get_weather()
        for k,v in params.items():
            if hasattr(w,k): setattr(w,k,v)
        world.set_weather(w)

        # multiple segments per condition
        for seg in range(args.segments_per_cond):
            # warmup wait
            got=False
            for _ in range(120):
                world.tick()
                if last["pts"] is not None: got=True; break
            if not got: log("[warn] no LiDAR yet, continuing ..."); continue

            map_short = world.get_map().name.split('/')[-1] if world.get_map() else "UnknownMap"
            scene = f"{map_short}_{weather_name}_{intensity}_seg{seg:02d}_{int(time.time())%100000}"
            out_dir = out_root/scene; out_dir.mkdir(parents=True, exist_ok=True)
            log(f"[4] Collect -> {out_dir} frames={args.frames_per_seg} sample_every={args.sample_every}")
            frame_idx=0
            for f in range(args.frames_per_seg):
                world.tick()
                if f % args.sample_every != 0: continue
                pts = last["pts"]
                if pts is None: continue
                pts_lidar = np.concatenate([carla_to_lidar_left_handed(pts[:,:3]), pts[:,3:4]], axis=1)

                # GT
                gts, names = [], []
                vehs = list(world.get_actors().filter("vehicle.*"))
                peds = list(world.get_actors().filter("walker.pedestrian*"))
                for a in vehs + peds:
                    if a.id == vehicle.id: continue
                    corners_w = (transform_to_matrix(a.get_transform()) @ np.hstack([carla_bbox_corners(a), np.ones((8,1),dtype=np.float32)]).T).T[:, :3]
                    corners_s = world_to_sensor(corners_w, transform_to_matrix(lidar.get_transform()))
                    corners_s[:,1] = -corners_s[:,1]
                    box7 = corners_to_box_lidar(corners_s)
                    if not np.isfinite(box7).all(): continue
                    cls = "Car" if a.type_id.startswith("vehicle.") else "Pedestrian"
                    gts.append(box7.tolist()); names.append(cls)

                fid=f"{frame_idx:06d}"
                (out_dir/f"{fid}.bin").write_bytes(pts_lidar.astype(np.float32).tobytes())
                rec={"scene_id": out_dir.name,"frame_id": fid,"town": map_short,"weather":weather_name,"intensity":intensity,"gt_boxes_lidar":gts,"names":names}
                (out_dir/f"{fid}.json").write_text(json.dumps(rec, ensure_ascii=False))
                meta.write(json.dumps(rec, ensure_ascii=False)+"\n"); meta.flush()
                frame_idx+=1
                if frame_idx % 20 == 0: log(f"[4] wrote {frame_idx} frames ...")
            log(f"[4] segment done: {frame_idx} frames")

    try:
        for wname, inten, params in WEATHERS:
            collect_condition(wname, inten, params)
        log("[OK] Done.")
    except Exception as e:
        log("[EXC] "+repr(e)); traceback.print_exc()
    finally:
        try: lidar.stop()
        except: pass
        for a in actors_extras + [vehicle, lidar]:
            try: a.destroy()
            except: pass
        try:
            s = world.get_settings(); s.synchronous_mode=False; world.apply_settings(s)
        except: pass
        meta.close()

if __name__ == "__main__":
    main()
