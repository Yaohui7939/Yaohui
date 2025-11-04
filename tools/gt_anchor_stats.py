import argparse, pickle, json
from pathlib import Path
import numpy as np

def in_range_xy(a, xr, yr):
    if len(a)==0: return a
    m=(a[:,0]>=xr[0])&(a[:,0]<=xr[1])&(a[:,1]>=yr[0])&(a[:,1]<=yr[1])
    return a[m]

def qstats(arr):
    if len(arr)==0: return {}
    arr=np.asarray(arr,float)
    return dict(
        count=int(len(arr)),
        p10=float(np.percentile(arr,10)),
        median=float(np.median(arr)),
        p90=float(np.percentile(arr,90))
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--infos_pkl', required=True)
    ap.add_argument('--xrange', type=float, nargs=2, default=[0,70.4])
    ap.add_argument('--yrange', type=float, nargs=2, default=[-40,40])
    ap.add_argument('--out_json', default='carla_pp_prcnn_benchmark/records/pp_anchor_stats.json')
    ap.add_argument('--yaml', help='若提供，将把 anchor_sizes 写回该 YAML（会生成 .bak 备份）')
    args = ap.parse_args()

    infos = pickle.load(open(args.infos_pkl,'rb'))
    per_cls = {'Car':[], 'Pedestrian':[]}
    for d in infos:
        ann=d['annos']
        boxes=np.asarray(ann.get('gt_boxes_lidar', ann.get('gt_boxes')), float)  # [N,7]
        names=np.asarray(ann['name'], dtype=object)
        boxes=in_range_xy(boxes, args.xrange, args.yrange)
        names=names[:len(boxes)]
        for cls in per_cls:
            per_cls[cls].append(boxes[names==cls])
    for k in per_cls:
        per_cls[k]=np.concatenate(per_cls[k], axis=0) if len(per_cls[k]) else np.zeros((0,7))

    out={}
    for cls in ['Car','Pedestrian']:
        a=per_cls[cls]
        dx,dy,dz = a[:,3], a[:,4], a[:,5]
        # OpenPCDet anchor_sizes 顺序是 [w, l, h] → [dy, dx, dz]
        out[cls]=dict(
            n=int(len(a)),
            dx=qstats(dx), dy=qstats(dy), dz=qstats(dz),
            suggest_anchor_sizes=[ round(float(np.median(dy)),3),
                                   round(float(np.median(dx)),3),
                                   round(float(np.median(dz)),3) ]
        )

    Path(Path(args.out_json).parent).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out_json,'w'), indent=2)
    print("== Anchor stats (in-range) ==")
    for cls in ['Car','Pedestrian']:
        s=out[cls]; W,L,H = s['suggest_anchor_sizes']
        print(f"{cls}: N={s['n']}  dy(median)={s['dy'].get('median')}  dx(median)={s['dx'].get('median')}  dz(median)={s['dz'].get('median')}")
        print(f"  SUGGEST anchor_sizes: [{W}, {L}, {H}]   # [w, l, h]")
    print(f"Saved: {args.out_json}")

    if args.yaml:
        import yaml, shutil
        ypath=Path(args.yaml)
        shutil.copyfile(ypath, ypath.with_suffix(ypath.suffix+'.bak'))
        cfg=yaml.safe_load(open(ypath,'r'))
        ag = cfg['MODEL']['DENSE_HEAD']['ANCHOR_GENERATOR_CONFIG']
        for item in ag:
            cls=item['class_name']
            if cls in out:
                item['anchor_sizes']=[[ float(x) for x in out[cls]['suggest_anchor_sizes'] ]]
        with open(ypath,'w') as fo:
            yaml.dump(cfg, fo, sort_keys=False)
        print(f"[ok] YAML patched and backed up: {ypath} (backup -> {ypath.with_suffix(ypath.suffix+'.bak')})")

if __name__=='__main__':
    main()
