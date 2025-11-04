
import os, argparse, numpy as np
from pathlib import Path

# --- class-color palette for BEV boxes ---
def _bev_color_for_class(name: str):
    palette = {
        'pedestrian': 'yellow',      # person: yellow
        'car':        'tab:blue',    # car: blue
        'truck':      'tab:orange',
        'bus':        'tab:red',
        'bicycle':    'tab:green',
        'motorcycle': 'tab:purple',
        'traffic_cone':'gold',
        'barrier':    'black',
        'trailer':    'tab:gray',
        'construction_vehicle': 'tab:brown',
        'unknown':    'black',
    }
    return palette.get((name or '').lower(), 'black')
# ---------------------------------------------------

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch

import torch
from torch.utils.data import DataLoader

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
from pcdet.models import build_network
from pcdet.utils import common_utils


def boxes_to_polys(boxes_xywlh, yaws):
    # input: Nx5 [x,y,w,l,h] and Nx1 yaw; output: list of N polygons (4x2)
    polys = []
    for (x, y, w, l, _), yaw in zip(boxes_xywlh, yaws):
        c, s = np.cos(yaw), np.sin(yaw)
        pts = np.array([[ l/2,  w/2],
                        [ l/2, -w/2],
                        [-l/2, -w/2],
                        [-l/2,  w/2]], dtype=np.float32)
        R = np.array([[c, -s],[s, c]], dtype=np.float32)
        pts = (pts @ R.T) + np.array([x, y], dtype=np.float32)
        polys.append(pts)
    return polys


def plot_bev(points_xy, polys, labels, class_names, out_png, title=''):
    # draw lidar points
    plt.figure(figsize=(6.2,6.2))
    ax = plt.gca()
    if points_xy.size > 0:
        ax.scatter(points_xy[:,0], points_xy[:,1], s=0.2)

    def name_for(lid:int):
        return class_names[lid-1] if 1 <= lid <= len(class_names) else 'unknown'

    legend_used = {}
    for poly, lid in zip(polys, labels):
        name = name_for(int(lid))
        col  = _bev_color_for_class(name)
        lw   = 2.0 if name=='pedestrian' else 1.2
        ax.add_patch(Polygon(poly, fill=False, edgecolor=col, linewidth=lw, alpha=0.95))
        legend_used[name] = col

    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-60,60); ax.set_ylim(-60,60)

    # per-class counts shown in title
    from collections import Counter
    cnt = Counter([name_for(int(l)) for l in labels])
    short = []
    for k in ('car','pedestrian','bicycle','motorcycle','bus','truck'):
        if cnt.get(k): short.append(f'{k[:3]}={cnt[k]}')
    ttl = title + ('  [' + ', '.join(short) + ']' if short else '')
    ax.set_title(ttl)

    if legend_used:
        handles = [Patch(edgecolor=c, facecolor='none', label=n) for n,c in sorted(legend_used.items())]
        ax.legend(handles=handles, loc='upper right', framealpha=0.9, fontsize=8)

    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()


def to_tensor_any(x, device):
    # move numeric arrays/tensors to device; keep strings/objects as-is
    if isinstance(x, np.ndarray):
        if np.issubdtype(x.dtype, np.number) or x.dtype == np.bool_:
            t = torch.from_numpy(x)
            if torch.is_floating_point(t):
                t = t.float()
            return t.to(device, non_blocking=True)
        else:
            return x
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_tensor_any(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_tensor_any(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(to_tensor_any(v, device) for v in x)
    return x


def get_points_xy_from_batch(batch):
    pts = batch.get('points', None)
    if pts is None: return np.zeros((0,2), dtype=np.float32)
    if isinstance(pts, torch.Tensor):
        pts = pts.detach().cpu().numpy()
        if pts.shape[1] >= 3:
            mask0 = (pts[:,0] == 0)    # take sample-0 only
            return pts[mask0, 1:3]
        return np.zeros((0,2), dtype=np.float32)
    if isinstance(pts, (list, tuple)) and len(pts) > 0:
        a = pts[0]
        if isinstance(a, torch.Tensor): a = a.detach().cpu().numpy()
        if isinstance(a, np.ndarray) and a.shape[1] >= 2:
            return a[:, :2]
    return np.zeros((0,2), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--max_num', type=int, default=8)
    ap.add_argument('--score_thresh', type=float, default=0.1)
    ap.add_argument('--out_dir', default='vis_bev_pred')
    args = ap.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    if 'MODEL' in cfg and 'POST_PROCESSING' in cfg.MODEL:
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH = float(args.score_thresh)

    logger = common_utils.create_logger()
    ds = NuScenesDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                         training=False, root_path=Path(args.data_path), logger=logger)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                    pin_memory=False, collate_fn=ds.collate_batch)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()

    if args.ckpt and os.path.isfile(args.ckpt):
        model.load_params_from_file(args.ckpt, logger=logger, to_cpu=(device.type=='cpu'))
        print('[LOAD] ckpt ->', args.ckpt)
    else:
        print('[WARN] no ckpt, using random init')

    os.makedirs(args.out_dir, exist_ok=True)

    # class names (prefer dataset.class_names)
    try:
        class_names = getattr(ds, 'class_names', None) or cfg.CLASS_NAMES
    except Exception:
        class_names = ['car','truck','construction_vehicle','bus','trailer',
                       'barrier','motorcycle','bicycle','pedestrian','traffic_cone']

    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= args.max_num: break
            batch = to_tensor_any(batch, device)
            pred_dicts, _ = model(batch)
            pred = pred_dicts[0] if isinstance(pred_dicts, list) else pred_dicts

            pts_xy = get_points_xy_from_batch(batch)

            boxes = pred.get('pred_boxes', None)
            scores = pred.get('pred_scores', None)
            labels = pred.get('pred_labels', None)

            polys, lbls = [], []
            if isinstance(boxes, torch.Tensor) and isinstance(scores, torch.Tensor):
                b = boxes.detach().cpu().numpy()
                s = scores.detach().cpu().numpy()
                m = s >= float(args.score_thresh)
                b, s = b[m], s[m]
                if labels is not None:
                    l = labels.detach().cpu().numpy().astype(np.int32).reshape(-1)[m]
                else:
                    l = np.ones((b.shape[0],), dtype=np.int32)  # fallback
                if b.shape[0] > 0:
                    # OpenPCDet box: x,y,z,dx,dy,dz,heading
                    xywlh = np.stack([b[:,0], b[:,1], b[:,4], b[:,3], b[:,5]], axis=1)
                    yaws  = b[:,6]
                    polys = boxes_to_polys(xywlh, yaws)
                    lbls  = l

            out = os.path.join(args.out_dir, f'pred_bev_{i:04d}.png')
            title = f'boxes={len(polys)}  thr={args.score_thresh}'
            plot_bev(pts_xy, polys, lbls, class_names, out_png=out, title=title)
            print('[WROTE]', out)

    print('[DONE] ->', args.out_dir)


if __name__ == '__main__':
    main()
