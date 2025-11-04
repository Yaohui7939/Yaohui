
import json, os, math, csv
from collections import defaultdict, Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load_pred_json(fp):
    # 期望结构：{frame_id: [{cls, score, x,y,w,l,yaw}, ...], ...}
    return json.load(open(fp,'r'))

def load_kitti_label2(dir_):
    # 仅取类型与 3D 尺寸、位姿；要求是 LiDAR 坐标导出的 KITTI 标签
    G = defaultdict(list)
    for txt in sorted(Path(dir_).glob('*.txt')):
        fid = txt.stem
        for line in open(txt):
            toks = line.strip().split()
            if not toks: continue
            name = toks[0].lower()
            if name not in ('car','pedestrian','cyclist'): continue
            # 这里假设写入时就是 LiDAR 坐标的 [x y z h w l ry]（CARLA导出的我们就是这么写的）
            # 若是相机坐标，请用你导出的版本；此脚本只做和我们录制器配套的快速评测
            try:
                h,w,l = map(float, toks[8:11])
                x,y,z = map(float, toks[11:14])
                ry    = float(toks[14])
            except:
                continue
            G[fid].append({'cls':name,'x':x,'y':y,'w':w,'l':l,'yaw':ry})
    return G

def box_poly(x,y,w,l,yaw):
    c,s = math.cos(yaw), math.sin(yaw)
    dx = np.array([[ l/2,  w/2],
                   [ l/2, -w/2],
                   [-l/2, -w/2],
                   [-l/2,  w/2]], dtype=np.float32)
    R = np.array([[c,-s],[s,c]], dtype=np.float32)
    pts = dx@R.T + np.array([x,y],dtype=np.float32)
    return pts

def poly_iou(p, q):
    # 简化的多边形 IoU：用 shapely 会更准，这里用栅格近似避免依赖
    xs = np.concatenate([p[:,0], q[:,0]]); ys = np.concatenate([p[:,1], q[:,1]])
    xmin,xmax = xs.min()-0.5, xs.max()+0.5
    ymin,ymax = ys.min()-0.5, ys.max()+0.5
    res = 200  # 分辨率越大越精确，耗时也越多
    gx = np.linspace(xmin, xmax, res)
    gy = np.linspace(ymin, ymax, res)
    XX,YY = np.meshgrid(gx,gy)
    def inside(poly):
        from matplotlib.path import Path as MPath
        return MPath(poly).contains_points(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
    A = inside(p)
    B = inside(q)
    inter = (A & B).sum()
    union = (A | B).sum()
    return inter / max(union,1)

def match_bev(gt, pr, iou_thr=0.5):
    # gt/pr: list of dict{cls,x,y,w,l,yaw,score?}
    used = set()
    tp=0; fp=0; fn=0
    pairs=[]
    for j,g in enumerate(gt):
        gp = box_poly(g['x'],g['y'],g['w'],g['l'],g['yaw'])
        best = (-1.0, -1)
        for i,p in enumerate(pr):
            if i in used or p['cls']!=g['cls']: continue
            pp = box_poly(p['x'],p['y'],p['w'],p['l'],p['yaw'])
            iou = poly_iou(gp,pp)
            if iou > best[0]: best=(iou,i)
        if best[0] >= iou_thr:
            used.add(best[1]); tp+=1; pairs.append((j,best[1],best[0]))
        else:
            fn+=1
    fp = sum(1 for i,_ in enumerate(pr) if i not in used)
    return tp,fp,fn,pairs

def eval_one(gt_dir, pred_json, out_png):
    GT = load_kitti_label2(gt_dir)
    PR = load_pred_json(pred_json)

    cls_list = ['car','pedestrian','cyclist']
    sums = {c: Counter() for c in cls_list}

    # 计算 per-class 的 TP/FP/FN，阈值固定 0.5（快速版）
    for fid, gts in GT.items():
        prs = PR.get(fid, [])
        for c in cls_list:
            g = [x for x in gts if x['cls']==c]
            p = [x for x in prs if x['cls']==c]
            tp,fp,fn,_ = match_bev(g,p, iou_thr=0.5)
            sums[c]['tp'] += tp
            sums[c]['fp'] += fp
            sums[c]['fn'] += fn

    ap_like = {}
    for c in cls_list:
        tp,fp,fn = sums[c]['tp'], sums[c]['fp'], sums[c]['fn']
        prec = tp / max(tp+fp,1)
        rec  = tp / max(tp+fn,1)
        # 这里没有 PR 曲线，给一个“AP-like”=prec*rec 的简化分数（足够做本周比较）
        ap_like[c] = prec*rec

    # 画对比柱状图
    fig,ax = plt.subplots(figsize=(6,4))
    xs = np.arange(len(cls_list))
    ax.bar(xs, [ap_like[c] for c in cls_list], width=0.5)
    ax.set_xticks(xs); ax.set_xticklabels([c.title() for c in cls_list])
    ax.set_ylim(0,1); ax.set_ylabel('AP-like (Prec*Rec, BEV IoU=0.5)')
    ax.grid(True,ls='--',alpha=0.4)
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()

    print('[SCORE]', {k: round(v,3) for k,v in ap_like.items()})
    print('[WROTE]', out_png)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--gt_dir', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out_png', required=True)
    args=ap.parse_args()
    eval_one(args.gt_dir, args.pred, args.out_png)
