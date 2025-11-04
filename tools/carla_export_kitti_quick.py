import argparse, math, random
from pathlib import Path
import numpy as np, carla

def ensure(p: Path): p.mkdir(parents=True, exist_ok=True)

def T44(t: carla.Transform):
    import numpy as np, math
    l, r = t.location, t.rotation
    cy, sy = math.cos(math.radians(r.yaw)), math.sin(math.radians(r.yaw))
    cp, sp = math.cos(math.radians(r.pitch)), math.sin(math.radians(r.pitch))
    cr, sr = math.cos(math.radians(r.roll)), math.sin(math.radians(r.roll))
    R = np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                  [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                  [  -sp,           cp*sr,           cp*cr ]], np.float32)
    T = np.eye(4, dtype=np.float32); T[:3,:3]=R; T[:3,3]=[l.x,l.y,l.z]; return T

def carla2kitti_cam44():
    P = np.array([[0,1,0],[0,0,1],[1,0,0]], np.float32)
    A = np.eye(4, dtype=np.float32); A[:3,:3]=P; return P, A

def kitti_calib(P2, R0, Tr):
    def row(a): return ' '.join(f'{x:.12e}' for x in a)
    Pstr=' '.join(row(P2[i]) for i in range(3))
    Rstr=' '.join(row(R0[i]) for i in range(3))
    Tstr=' '.join(row(Tr[i])  for i in range(3))
    return (f"P0: {Pstr}\nP1: {Pstr}\nP2: {Pstr}\nP3: {Pstr}\n"
            f"R0_rect: {Rstr}\nTr_velo_to_cam: {Tstr}\nTr_imu_to_velo: 1 0 0 0  0 1 0 0  0 0 1 0\n")

def classify(a: carla.Actor):
    tid=a.type_id
    if tid.startswith('vehicle.'): return 'Car'
    if tid.startswith('walker.pedestrian'): return 'Pedestrian'
    if tid.startswith('vehicle.bicycle') or tid.startswith('vehicle.motorcycle'): return 'Cyclist'
    return None

def bbox2d(P2, P3, Twc, a:carla.Actor):
    import numpy as np, math
    bb=a.bounding_box; ex,ey,ez=bb.extent.x,bb.extent.y,bb.extent.z
    def corners():
        return np.array([[ ex,  ey,  ez],[ ex, -ey,  ez],[-ex,-ey, ez],[-ex, ey, ez],
                         [ ex,  ey, -ez],[ ex,-ey, -ez],[-ex,-ey,-ez],[-ex, ey,-ez]],np.float32)
    T_aw=T44(a.get_transform()); C=Twc
    cor=w2c=np.hstack([ (T_aw@np.hstack([corners(),np.ones((8,1),np.float32)]).T).T[:,:3], np.ones((8,1),np.float32) ])
    cor=(C@cor.T).T[:,:3]            # CARLA cam
    cor=(P3@cor.T).T                 # KITTI cam
    Z=np.clip(cor[:,2],1e-3,None); u=P2[0,0]*cor[:,0]/Z+P2[0,2]; v=P2[1,1]*cor[:,1]/Z+P2[1,2]
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--out', required=True); ap.add_argument('--seconds', type=float, default=6.0)
    ap.add_argument('--freq', type=float, default=10.0); ap.add_argument('--ego_autopilot', action='store_true')
    ap.add_argument('--weather', default=''); ap.add_argument('--width', type=int, default=1242)
    ap.add_argument('--height', type=int, default=375); ap.add_argument('--fov', type=float, default=90.0)
    args=ap.parse_args()
    root=Path(args.out); V=root/'velodyne'; L=root/'label_2'; C=root/'calib'
    for d in (V,L,C): ensure(d)

    client=carla.Client(args.host,args.port); client.set_timeout(5.0)
    world=client.get_world(); print(f"[INFO] Connected {args.host}:{args.port}, map={world.get_map().name}")
    if args.weather:
        try:
            preset=getattr(carla.WeatherParameters,args.weather); world.set_weather(preset); print(f"[INFO] weather={args.weather}")
        except Exception: print("[WARN] unknown weather, skip")

    settings=world.get_settings(); orig=settings
    settings.synchronous_mode=True; settings.fixed_delta_seconds=1.0/args.freq; world.apply_settings(settings)

    bp=world.get_blueprint_library()
    vehs=world.get_actors().filter('vehicle.*')
    ego=vehs[0] if len(vehs)>0 else None; spawned=False
    if ego is None:
        ego=world.spawn_actor(bp.find('vehicle.tesla.model3'), random.choice(world.get_map().get_spawn_points()))
        spawned=True; print("[INFO] spawned ego")
    if args.ego_autopilot: ego.set_autopilot(True)

    lidar_bp=bp.find('sensor.lidar.ray_cast')
    lidar_bp.set_attribute('channels','64'); lidar_bp.set_attribute('range','80')
    lidar_bp.set_attribute('upper_fov','10'); lidar_bp.set_attribute('lower_fov','-30')
    lidar_bp.set_attribute('rotation_frequency', str(args.freq)); lidar_bp.set_attribute('points_per_second','1300000')
    lidar=world.spawn_actor(lidar_bp, carla.Transform(carla.Location(z=2.2)), attach_to=ego)

    cam_bp=bp.find('sensor.camera.rgb'); cam_bp.set_attribute('image_size_x',str(args.width))
    cam_bp.set_attribute('image_size_y',str(args.height)); cam_bp.set_attribute('fov',str(args.fov))
    cam=world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0.5,z=1.5)), attach_to=ego)

    buf=[]
    lidar.listen(lambda data: buf.append((data.frame, np.frombuffer(data.raw_data,dtype=np.float32).reshape(-1,4))))

    fx=fy=args.width/(2*math.tan(math.radians(args.fov)/2)); cx,cy=args.width/2.0,args.height/2.0
    P2=np.array([[fx,0,cx,0],[0,fy,cy,0],[0,0,1,0]],np.float32); R0=np.eye(3, dtype=np.float32)
    P3,P4=carla2kitti_cam44()

    total=int(args.seconds*args.freq+1e-6); print(f"[REC] target {total} frames @ {args.freq}Hz → {root}")
    kid=0
    try:
        for i in range(total):
            world.tick(); snap=world.get_snapshot(); frame=snap.frame
            Twc=T44(cam.get_transform()); Tlw=T44(lidar.get_transform()); Tcw=np.linalg.inv(Twc)
            Tr=(P4 @ (Tcw @ Tlw))[:3,:4]

            labels=[]
            actors=world.get_actors()
            for a in list(actors.filter('vehicle.*')) + list(actors.filter('walker.pedestrian.*')):
                if a.id==ego.id: continue
                cls=classify(a)
                if cls is None:
                    continue
                bb=a.bounding_box; ex,ey,ez=bb.extent.x,bb.extent.y,bb.extent.z
                # 位置(底中心) in KITTI cam:
                pw=np.array([a.get_transform().location.x, a.get_transform().location.y, a.get_transform().location.z, 1],np.float32)
                pc=(Tcw @ pw)[:3]; pk=(P3 @ pc.reshape(3,1)).reshape(3)
                h,w,l=2*ez,2*ey,2*ex; loc=pk.copy(); loc[1]+=h/2.0
                # yaw:
                fwd=np.array([a.get_transform().get_forward_vector().x,
                              a.get_transform().get_forward_vector().y,
                              a.get_transform().get_forward_vector().z],np.float32)
                fwd=(Tcw[:3,:3] @ fwd.reshape(3,1)).reshape(3); fwd=(P3 @ fwd.reshape(3,1)).reshape(3)
                ry=math.atan2(fwd[0],fwd[2])
                # 2D：
                box=bbox2d(P2,P3,Tcw,a)
                labels.append(f"{cls} 0 0 0 {box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[3]:.2f} {h:.2f} {w:.2f} {l:.2f} {loc[0]:.2f} {loc[1]:.2f} {loc[2]:.2f} {ry:.3f}")

            # 写 calib / label
            (C/f"{kid:06d}.txt").write_text(kitti_calib(P2,R0,Tr))
            (L/f"{kid:06d}.txt").write_text('\n'.join(labels)+('\n' if labels else ''))

            # 写 velodyne：找同 frame
            pts=None
            for fr,arr in reversed(buf):
                if fr==frame: pts=arr; break
            if pts is None and buf: pts=buf[-1][1]
            if pts is not None: (V/f"{kid:06d}.bin").write_bytes(pts.astype(np.float32).tobytes())

            kid+=1
            print(f"[REC] frame {i+1}/{total}", flush=True)

        print(f"[DONE] wrote {kid} frames → {root}")

    finally:
        try: lidar.stop(); cam.stop()
        except: pass
        for a in [lidar, cam]:
            try: a.destroy()
            except: pass
        if 'spawned' in locals() and spawned:
            try: ego.destroy()
            except: pass
        world.apply_settings(orig)

if __name__=="__main__":
    main()
