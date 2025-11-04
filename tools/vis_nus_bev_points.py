import os, pickle, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

ap = argparse.ArgumentParser()
ap.add_argument('--pkl', required=True)
ap.add_argument('--root', default='/data/nuScenes')
ap.add_argument('--out', default='vis_bev_pts')
ap.add_argument('--max_num', type=int, default=12)
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
D = pickle.load(open(args.pkl,'rb'))
infos = D['infos'] if isinstance(D,dict) else D

def load_bin(fp):
    a = np.fromfile(fp, dtype=np.float32).reshape(-1,5)
    return a[:, :4]  # x,y,z,intensity

for i,it in enumerate(infos[:args.max_num]):
    lp = it.get('lidar_path') or it.get('lidar_points',{}).get('lidar_path') or it.get('lidar_file')
    if not lp:
        print('[SKIP] no lidar path in info'); continue
    fp = os.path.join(args.root, lp)
    if not os.path.isfile(fp):
        print('[MISS]', fp); continue
    pts = load_bin(fp)
    x,y = pts[:,0], pts[:,1]
    plt.figure(figsize=(6,6))
    plt.scatter(x, y, s=0.2)
    plt.xlabel('x'); plt.ylabel('y'); plt.axis('equal'); plt.xlim(-60,60); plt.ylim(-60,60)
    out = os.path.join(args.out, f'bev_{i:04d}.png')
    plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
    print('[WROTE]', out)
print('[DONE]', args.out)
