
import os, argparse, csv, time, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch
import torch
from torch.utils.data import DataLoader
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network
from pcdet.datasets import DatasetTemplate
from pcdet.utils import common_utils

# 类别配色（你也可以换成自己喜欢的颜色）
COLOR = {
    'car': '#1f77b4',
    'pedestrian': '#ff7f0e',
    'cyclist': '#2ca02c',
    'bicycle': '#2ca02c',   # 自行车和 cyclist 统一颜色
    'bus': '#9467bd',
    'truck': '#8c564b',
    'unknown': '#d62728',
}
def color_for(name: str) -> str:
    return COLOR.get(name.lower(), COLOR['unknown'])


def color_for(name):
    pal={'pedestrian':'yellow','car':'tab:blue','truck':'tab:orange','bus':'tab:red',
         'bicycle':'tab:green','cyclist':'tab:green','motorcycle':'tab:purple',
         'traffic_cone':'gold','barrier':'black','trailer':'tab:gray',
         'construction_vehicle':'tab:brown','unknown':'black'}
    return pal.get((name or '').lower(),'black')

class CarlaBinKittiDemo(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, bin_dir, training=False):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=None, logger=None)
        p=Path(bin_dir); self.bin_paths=sorted([str(x) for x in p.glob('*.bin')])
        if not self.bin_paths: raise RuntimeError(f'No .bin files under {bin_dir}')
    def __len__(self): return len(self.bin_paths)
    def __getitem__(self, idx):
        fp=self.bin_paths[idx]
        pts=np.fromfile(fp, dtype=np.float32).reshape(-1,4)
        data={'points':pts,'frame_id':Path(fp).stem}
        return self.prepare_data(data)

def boxes_to_polys(xywlh,yaws):
    polys=[]
    for (x,y,w,l,_),yaw in zip(xywlh,yaws):
        c,s=np.cos(yaw),np.sin(yaw)
        pts=np.array([[ l/2,  w/2],[ l/2,-w/2],[-l/2,-w/2],[-l/2, w/2]],dtype=np.float32)
        R=np.array([[c,-s],[s,c]],dtype=np.float32)
        polys.append((pts@R.T)+np.array([x,y],dtype=np.float32))
    return polys

def to_device(batch, device):
    import numpy as np, torch
    def conv(x):
        if isinstance(x,np.ndarray):
            if np.issubdtype(x.dtype,np.number) or x.dtype==np.bool_:
                t=torch.from_numpy(x)
                if t.dtype.is_floating_point: t=t.float()
                return t.to(device, non_blocking=True)
            return x
        if isinstance(x,torch.Tensor): return x.to(device, non_blocking=True)
        return x
    if isinstance(batch,dict): return {k:to_device(v,device) for k,v in batch.items()}
    if isinstance(batch,(list,tuple)): return type(batch)(to_device(v,device) for v in batch)
    return conv(batch)

def plot_bev(points_xy, polys, labels, class_names, out_png, title=''):
    plt.figure(figsize=(6.2,6.2)); ax=plt.gca()
    if points_xy.size>0: ax.scatter(points_xy[:,0], points_xy[:,1], s=0.2)
    def name_of(lid): return class_names[lid-1] if 1<=lid<=len(class_names) else 'unknown'
    legend={}
    for poly,lid in zip(polys,labels):
        nm = name_of(int(lid)).lower()
        col = color_for(nm)
        lw = 2.0 if nm == 'pedestrian' else 1.2
        ax.add_patch(Polygon(poly, fill=False, edgecolor=col, linewidth=lw, alpha=0.95))
        legend[nm] = col

    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_aspect('equal'); ax.set_xlim(-60,60); ax.set_ylim(-60,60)
    from collections import Counter
    cnt=Counter([name_of(int(l)) for l in labels])
    brief=', '.join([f'{k[:3].lower()}={cnt[k]}' for k in ('car','pedestrian','bicycle','cyclist','bus','truck') if cnt.get(k)])
    if title or brief: ax.set_title((title or '') + (f'  [{brief}]' if brief else ''))
    if legend:
        handles=[Patch(edgecolor=c, facecolor='none', label=n.capitalize()) for n,c in sorted(legend.items())]
        ax.legend(handles=handles, loc='upper right', framealpha=0.9, fontsize=8)
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()

def empty_coords(coords):
    import numpy as np, torch
    if coords is None: return True
    if isinstance(coords, torch.Tensor): return coords.numel()==0
    if isinstance(coords, np.ndarray):   return coords.size==0
    return False

def maybe_override_pc_range(arg_str):
    if not arg_str: return None
    vals=[float(x) for x in arg_str.split()]
    assert len(vals)==6, '--pc_range expects 6 numbers: xmin ymin zmin xmax ymax zmax'
    return vals

def apply_pc_range_to_cfg(cfg, rng):
    # 覆盖点云裁剪范围
    cfg.DATA_CONFIG.POINT_CLOUD_RANGE = rng
    # data_processor 里也同步
    for proc in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if proc.get('NAME')=='filter_by_range':
            proc['POINT_CLOUD_RANGE']=rng
    # 锚框范围同步（KITTI 模型有这个项）
    if hasattr(cfg.MODEL, 'ANCHOR_GENERATOR_CONFIG'):
        ag = cfg.MODEL.ANCHOR_GENERATOR_CONFIG
        for g in ag:
            g['ANCHOR_RANGES']=[rng]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--bin_dir', required=True)
    ap.add_argument('--out_dir', default='vis_demo_color')
    ap.add_argument('--max_num', type=int, default=64)
    ap.add_argument('--score_thresh', type=float, default=0.1)
    ap.add_argument('--dump_csv', default='')
    ap.add_argument('--model_tag', default='')
    ap.add_argument('--pc_range', default='', help='override point cloud range: "xmin ymin zmin xmax ymax zmax"')
    args=ap.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    # 覆盖阈值
    try:
        if 'MODEL' in cfg and 'POST_PROCESSING' in cfg.MODEL:
            cfg.MODEL.POST_PROCESSING.SCORE_THRESH=float(args.score_thresh)
    except Exception:
        pass
    # 可选：覆盖点云范围
    rng = maybe_override_pc_range(args.pc_range)
    if rng is not None:
        apply_pc_range_to_cfg(cfg, rng)

    class_names=[str(x) for x in list(cfg.CLASS_NAMES)]
    ds  = CarlaBinKittiDemo(cfg.DATA_CONFIG, class_names, args.bin_dir, training=False)
    dl  = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=ds.collate_batch)

    model=build_network(model_cfg=cfg.MODEL, num_class=len(class_names), dataset=ds)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    logger=common_utils.create_logger()
    model.load_params_from_file(args.ckpt, logger=logger, to_cpu=(device.type=='cpu'))
    print('[LOAD]', args.ckpt)

    os.makedirs(args.out_dir, exist_ok=True)
    writer=None
    if args.dump_csv:
        os.makedirs(os.path.dirname(args.dump_csv) or '.', exist_ok=True)
        writer=csv.writer(open(args.dump_csv,'w',newline=''))
        writer.writerow(['img','model','thr','lat_ms','total']+[f'cnt_{n}' for n in class_names])

    skipped=0
    with torch.no_grad():
        for i,batch in enumerate(dl):
            if i>=args.max_num: break
            should_skip = False
            if 'voxel_coords' in batch and empty_coords(batch['voxel_coords']):
                should_skip = True
            if should_skip:
                print('[SKIP] no voxels for', batch.get('frame_id', ['?'])[0])
                skipped += 1; continue
            batch=to_device(batch, device)

            t0=time.time()
            pred_list,_=model(batch)
            lat_ms=(time.time()-t0)*1000.0

            pred=pred_list[0]
            boxes, scores, labels = pred.get('pred_boxes'), pred.get('pred_scores'), pred.get('pred_labels')
            polys,lbls=[],[]
            if isinstance(boxes,torch.Tensor) and isinstance(scores,torch.Tensor):
                b=boxes.detach().cpu().numpy(); s=scores.detach().cpu().numpy()
                m=s>=float(args.score_thresh); b=b[m]
                l= labels.detach().cpu().numpy().astype(np.int32).reshape(-1)[m] if labels is not None else np.ones((b.shape[0],),np.int32)
                if b.shape[0]>0:
                    xywlh=np.stack([b[:,0],b[:,1],b[:,4],b[:,3],b[:,5]],axis=1); yaws=b[:,6]
                    polys=boxes_to_polys(xywlh,yaws); lbls=l

            pts=batch['points'].detach().cpu().numpy()
            pts_xy=pts[pts[:,0]==0][:,1:3] if pts.size else np.zeros((0,2),np.float32)

            out_png=os.path.join(args.out_dir, f"{batch['frame_id'][0]}.png")
            plot_bev(pts_xy, polys, lbls, class_names, out_png, title=f"boxes={len(polys)}  thr={args.score_thresh}")
            print(f"[WROTE] {out_png}  ({lat_ms:.1f} ms)")

            if writer is not None:
                from collections import Counter
                nm=[class_names[x-1] if 1<=x<=len(class_names) else 'unknown' for x in lbls]
                cnt=Counter(nm)
                row=[Path(out_png).name, args.model_tag or 'model', args.score_thresh, round(lat_ms,2), len(lbls)]
                row += [int(cnt.get(n,0)) for n in class_names]
                writer.writerow(row)

    print(f"[DONE] -> {args.out_dir}  (skipped {skipped} frames)")
if __name__=='__main__':
    main()
