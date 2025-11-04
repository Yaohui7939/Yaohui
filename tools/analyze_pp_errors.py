import argparse, json, math, pickle, sys
from pathlib import Path
import numpy as np

def wrap_pi(a):
    a = (a + np.pi) % (2*np.pi) - np.pi
    return a

def bev_iou_rot(b1, b2):
    # b*: [x,y,z,dx,dy,dz,yaw]
    # 用 C 扩展（如果存在）
    try:
        sys.path.append(str(Path(__file__).parent))
        from _bev_geom import obb_bev_iou
        return obb_bev_iou(b1[0],b1[1],b1[3],b1[4],b1[6], b2[0],b2[1],b2[3],b2[4],b2[6])
    except Exception:
        # 退化为 AABB IoU（近似）
        cx,cy,dx,dy = b1[0],b1[1],b1[3],b1[4]
        Cx,Cy,Dx,Dy = b2[0],b2[1],b2[3],b2[4]
        x1_min, x1_max = cx - dx/2, cx + dx/2
        y1_min, y1_max = cy - dy/2, cy + dy/2
        x2_min, x2_max = Cx - Dx/2, Cx + Dx/2
        y2_min, y2_max = Cy - Dy/2, Cy + Dy/2
        inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
        inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
        inter = inter_w * inter_h
        union = dx*dy + Dx*Dy - inter + 1e-8
        return inter / union

def greedy_match(preds, gts, thr):
    # 返回匹配对索引 [(pi, gi, iou), ...]，按 pred 分数降序贪心
    if len(preds)==0 or len(gts)==0: return []
    scores = preds[:, -1]
    order = np.argsort(-scores)
    used = set()
    matches=[]
    for pi in order:
        best=-1; best_iou=0.0
        for gi in range(len(gts)):
            if gi in used: continue
            iou = bev_iou_rot(preds[pi,:7], gts[gi])
            if iou>best_iou:
                best_iou=iou; best=gi
        if best>=0 and best_iou>=thr:
            used.add(best)
            matches.append((pi,best,best_iou))
    return matches

def quantiles(a):
    if len(a)==0: return dict(count=0)
    a = np.asarray(a, float)
    return dict(
        count=int(len(a)),
        mean=float(np.mean(a)),
        median=float(np.median(a)),
        p90=float(np.percentile(a,90)),
        p95=float(np.percentile(a,95)),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump_dir', required=True)
    ap.add_argument('--infos_pkl', required=True)
    ap.add_argument('--iou', type=float, default=0.5)
    ap.add_argument('--out_json', default='carla_pp_prcnn_benchmark/records/pp_error_stats.json')
    ap.add_argument('--xrange', type=float, nargs=2, default=[0,70.4])
    ap.add_argument('--yrange', type=float, nargs=2, default=[-40,40])
    args = ap.parse_args()

    dump = Path(args.dump_dir)/'preds.jsonl'
    infos = pickle.load(open(args.infos_pkl,'rb'))

    pred_label_to_name = {1:'Car', 2:'Pedestrian'}
    classes = ['Car','Pedestrian']

    XR, YR = args.xrange, args.yrange

    stats = {c: dict(dx=[],dy=[],dist=[],reldx=[],reldy=[],yawr=[], iou=[]) for c in classes}
    matched_cnt = {c:0 for c in classes}
    total_cnt = {c:0 for c in classes}

    with open(dump,'r') as f:
        for i,line in enumerate(f):
            rec = json.loads(line)
            P = np.array(rec.get('boxes_lidar', []), float)    # [N,7]
            L = np.array(rec.get('labels', []), int)           # [N]
            S = np.array(rec.get('scores', []), float)         # [N]
            if len(P)==0:
                continue
            # 将分数拼到最后一列，便于匹配
            P = np.concatenate([P, S[:,None]], axis=1)

            ann = infos[i]['annos']
            G = np.array(ann.get('gt_boxes_lidar', ann.get('gt_boxes')), float)  # [M,7]
            N = np.array(ann.get('name'), dtype=object)                           # [M]

            # in-range 过滤（对 GT）
            if len(G):
                m = (G[:,0]>=XR[0])&(G[:,0]<=XR[1])&(G[:,1]>=YR[0])&(G[:,1]<=YR[1])
                G, N = G[m], N[m]

            for cid,name in enumerate(classes, start=1):
                P_c = P[L==cid]
                G_c = G[N==name] if len(G) else G
                total_cnt[name] += len(G_c)

                matches = greedy_match(P_c, G_c, args.iou)
                matched_cnt[name] += len(matches)
                for (pi, gi, iou) in matches:
                    b = P_c[pi,:7]; g = G_c[gi]
                    dx = b[0]-g[0]; dy=b[1]-g[1]
                    dist = math.hypot(dx,dy)
                    reldx = (b[3]-g[3])/(g[3]+1e-8)
                    reldy = (b[4]-g[4])/(g[4]+1e-8)
                    yawr = abs(wrap_pi(b[6]-g[6]))
                    stats[name]['dx'].append(dx)
                    stats[name]['dy'].append(dy)
                    stats[name]['dist'].append(dist)
                    stats[name]['reldx'].append(reldx)
                    stats[name]['reldy'].append(reldy)
                    stats[name]['yawr'].append(yawr)
                    stats[name]['iou'].append(iou)

    summary={}
    for name in classes:
        s=stats[name]
        summary[name]={
            'matched': matched_cnt[name],
            'gt': total_cnt[name],
            'match_rate': float(matched_cnt[name]/max(1,total_cnt[name])),
            'dx': quantiles(s['dx']),
            'dy': quantiles(s['dy']),
            'dist': quantiles(s['dist']),
            'reldx': quantiles(s['reldx']),
            'reldy': quantiles(s['reldy']),
            'yawr_rad': quantiles(s['yawr']),
            'iou': quantiles(s['iou']),
        }

    Path(Path(args.out_json).parent).mkdir(parents=True, exist_ok=True)
    json.dump(dict(iou_thr=args.iou, summary=summary), open(args.out_json,'w'), indent=2)
    print("== Error stats (IoU>=%.2f) ==" % args.iou)
    for name in classes:
        s=summary[name]
        print(f"{name}: match {s['matched']}/{s['gt']} ({s['match_rate']:.1%})")
        print("  |Δx|/|Δy|/dist  median: %.2f / %.2f / %.2f" % (
            abs(s['dx']['median']), abs(s['dy']['median']), s['dist']['median']))
        print("  rel size (dx,dy) median: %.3f / %.3f" % (s['reldx']['median'], s['reldy']['median']))
        print("  yaw err median(deg): %.1f" % (s['yawr_rad']['median']*180/np.pi))
        print("  IoU median: %.3f" % (s['iou']['median']))
    print(f"Saved: {args.out_json}")
