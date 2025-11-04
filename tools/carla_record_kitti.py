import os, csv, math, argparse, time, numpy as np
from pathlib import Path
from queue import Queue, Empty
import carla

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='~/data/carla_rec', help='输出根目录（含 velodyne/ 和 poses.csv）')
    ap.add_argument('--seconds', type=int, default=15, help='录制时长（秒）')
    ap.add_argument('--host', default=os.environ.get('WIN_IP','127.0.0.1'))
    ap.add_argument('--port', type=int, default=2000)
    # LiDAR 参数（近似 nuScenes HDL-32E）
    ap.add_argument('--channels', type=int, default=32)
    ap.add_argument('--freq', type=float, default=20.0)        # rotation_frequency (Hz)
    ap.add_argument('--range', type=float, default=80.0)       # m
    ap.add_argument('--upper_fov', type=float, default=10.0)
    ap.add_argument('--lower_fov', type=float, default=-30.0)
    ap.add_argument('--pps', type=int, default=1200000)        # points_per_second
    ap.add_argument('--noise', type=float, default=0.02)       # 高斯噪声 std
    ap.add_argument('--weather', default='', help='如 NightFog / HardRainNoon / ClearNoon；留空不改')
    args = ap.parse_args()

    out_root = Path(args.out).expanduser()
    (out_root/'velodyne').mkdir(parents=True, exist_ok=True)
    poses_fp = open(out_root/'poses.csv','w', newline='')
    poses_csv = csv.writer(poses_fp); poses_csv.writerow(['frame','timestamp','x','y','z','roll','pitch','yaw'])

    client = carla.Client(args.host, args.port); client.set_timeout(5.0)
    world  = client.get_world()
    print(f'[INFO] Connected to {args.host}:{args.port}, map={world.get_map().name}')

    if args.weather:
        try:
            wp = getattr(carla.WeatherParameters, args.weather)
            world.set_weather(wp)
            print('[INFO] set weather =', args.weather)
        except Exception:
            print('[WARN] unknown weather name, skipped.')

    # 同步 20Hz
    original_settings = world.get_settings()
    tm = client.get_trafficmanager(); tm.set_synchronous_mode(True)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / args.freq
    world.apply_settings(settings)

    actors = []
    try:
        bp = world.get_blueprint_library()
        veh_bp = bp.filter('vehicle.tesla.model3')[0]
        spawn  = world.get_map().get_spawn_points()[0]
        vehicle = world.try_spawn_actor(veh_bp, spawn); assert vehicle is not None, 'vehicle spawn failed'
        actors.append(vehicle); vehicle.set_autopilot(True, tm.get_port())

        lidar_bp = bp.find('sensor.lidar.ray_cast')
        lidar_bp.set_attribute('channels',           str(args.channels))
        lidar_bp.set_attribute('rotation_frequency', str(args.freq))
        lidar_bp.set_attribute('range',              str(args.range))
        lidar_bp.set_attribute('upper_fov',          str(args.upper_fov))
        lidar_bp.set_attribute('lower_fov',          str(args.lower_fov))
        lidar_bp.set_attribute('points_per_second',  str(args.pps))
        lidar_bp.set_attribute('noise_stddev',       str(args.noise))
        lidar_tf = carla.Transform(carla.Location(x=0.0, y=0.0, z=2.0))
        lidar = world.spawn_actor(lidar_bp, lidar_tf, attach_to=vehicle); actors.append(lidar)

        q_lidar = Queue(); lidar.listen(q_lidar.put)

        n_frames = int(args.seconds * args.freq)
        print(f'[REC] writing to {out_root}  ({n_frames} frames @ {args.freq}Hz)')
        for i in range(n_frames):
            world.tick()
            try:
                meas = q_lidar.get(timeout=2.0)
            except Empty:
                print('[WARN] lidar queue empty'); continue
            arr = np.frombuffer(meas.raw_data, dtype=np.float32).reshape(-1,4)
            (out_root/'velodyne'/f'{i:06d}.bin').write_bytes(arr.tobytes())

            tf = lidar.get_transform()
            loc, rot = tf.location, tf.rotation
            poses_csv.writerow([i, meas.timestamp, loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw])

        print('[DONE] wrote', len(list((out_root/'velodyne').glob('*.bin'))), 'frames + poses.csv')
    finally:
        # 先停止回调再销毁，避免 destroyed actor 异常
        try:
            lidar.stop()
            lidar.listen(lambda e: None)
        except Exception:
            pass
        time.sleep(0.2)
        
        for a in actors[::-1]:
            try: a.destroy()
            except: pass
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        poses_fp.close()

if __name__ == '__main__':
    main()
