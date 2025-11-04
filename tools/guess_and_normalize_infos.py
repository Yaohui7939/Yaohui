import argparse, json, pickle, numpy as np
from pathlib import Path
import math

# ---------- 几何工具：旋转矩形角点 / 多边形裁剪 / 面积 / 旋转IoU ----------
def rect_corners(x,y,dx,dy,yaw):
    c,s = math.cos(yaw), math.sin(yaw)
    hx,hy = dx/2.0, dy/2.0
    pts = [(+hx,+hy),(+hx,-hy),(-hx,-hy),(-hx,+hy)]
    out = []
    for px,py in pts:
        out.append((c*px - s*py + x, s*px + c*py + y))
    return out  # 顺时针

def poly_area(pts):
    if len(pts) < 3: return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1,y1 = pts[i]
        x2,y2 = pts[(i+1)%len(pts)]
        a += x1*y2 - x2*y1
    return abs(a) * 0.5

def intersect_poly(subject, clipper):
    # Sutherland–Hodgman
    def inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0.0
    def compute_inter(a, b, p, q):
        # 求 ab 与 pq 直线交点
        ax,ay = a; bx,by = b; px,py = p; qx,qy = q
        A1 = by - ay; B1 = ax - bx; C1 = A1*ax + B1*ay
        A2 = qy - py; B2 = px - qx; C2 = A2*px + B2*py
        det = A1*B2 - A2*B1
        if abs(det) < 1e-9:
            return b  # 近似平行，退化返回 b
        x = (B2*C1 - B1*C2) / det
        y = (A1*C2 - A2*C1) / det
        return (x,y)

    output = subject[:]
    for i in range(len(clipper)):
        input_list = output
        output = []
        A = clipper[i]
        B = clipper[(i+1)%len(clipper)]
        if not input_list:
            break
        S = input_list[-1]
        for E in input_list:
            if inside(E, A, B):
                if not inside(S, A, B):
                    output.append(compute_inter(S, E, A, B))
                output.append(E)
            elif inside(S, A, B):
                output.append(compute_inter(S, E, A, B))
            S = E
    return output

def iou_rot(p, g):
    # p,g: (x,y,dx,dy,yaw)
    Pc = rect_corners(*p)
    Gc = rect_corners(*g)
    inter_poly = intersect_poly(Pc, Gc)
    inter = poly_area(inter_poly)
    ap = poly_area(Pc); ag = poly_area(Gc)
    union = ap + ag - inter + 1e-8
    return inter / union

# ---------- 数据配对 & 组合打分 ----------
def center_pairs(Pxy, Gxy, thr=1.5):
    if len(Pxy)==0 or len(Gxy)==0: return np.zeros((0,2), int)
    d2 = (Pxy[:,None,:] - Gxy[None,:,:])**2
    d = np.sqrt(d2.sum(-1))
    j = d.argmin(1)
    sel = d[np.arange(len(Pxy)), j] < thr
    return np.stack([np.arange(len(Pxy))[sel], j[sel]], axis=1)

def apply_combo(G, dim_swap=False, yaw_unit='rad', yaw_sign=+1, yaw_offset=0.0):
    A = G.copy().astype(float)
    if dim_swap:
        A[:,[3,4]] = A[:,[4,3]]
    if yaw_unit == 'deg':
        A[:,6] = np.deg2rad(A[:,6])
    A[:,6] = yaw_sign * A[:,6] + yaw_offset
    return A

def score_combo_rotIoU(preds, infos, dim_swap, yaw_unit, yaw_sign, yaw_offset, max_frames=60):
    iou_sum = 0.0; iou_cnt = 0
    for r, info in zip(preds[:max_frames], infos[:max_frames]):
        P = np.array(r.get('boxes_lidar', []), float)
        if P.size==0: continue
        G0 = np.asarray(info['annos'].get('gt_boxes_lidar', []), float)
        if G0.size==0: continue
        G = apply_combo(G0, dim_swap=dim_swap, yaw_unit=yaw_unit, yaw_sign=yaw_sign, yaw_offset=yaw_offset)
        pairs = center_pairs(P[:,:2], G[:,:2], thr=1.5)
        if len(pairs)==0: continue
        for ip, ig in pairs:
            pp = (P[ip,0], P[ip,1], P[ip,3], P[ip,4], P[ip,6])
            gg = (G[ig,0], G[ig,1], G[ig,3], G[ig,4], G[ig,6])
            iou_sum += iou_rot(pp, gg)
            iou_cnt += 1
    return iou_sum / max(1, iou_cnt), iou_cnt

# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dump', required=True)
    ap.add_argument('--in_infos', required=True)
    ap.add_argument('--out_infos', required=True)
    args = ap.parse_args()

    dump = Path(args.pred_dump)
    preds = [json.loads(x) for x in open(dump/'preds.jsonl','r')]
    infos = pickle.load(open(args.in_infos,'rb'))

    yaw_offsets = [0.0, math.pi/2, -math.pi/2, math.pi]

    best = None
    for dim_swap in [False, True]:
        for yaw_unit in ['rad','deg']:
            for yaw_sign in [+1,-1]:
                for yaw_offset in yaw_offsets:
                    mean_iou, cnt = score_combo_rotIoU(
                        preds, infos, dim_swap, yaw_unit, yaw_sign, yaw_offset, max_frames=60
                    )
                    cand = (mean_iou, cnt, (dim_swap, yaw_unit, yaw_sign, yaw_offset))
                    if (best is None) or (cand > best):
                        best = cand

    mean_iou, cnt, (dim_swap, yaw_unit, yaw_sign, yaw_offset) = best
    print(f"[auto-guess-rotIoU] best: dim_swap={dim_swap}, yaw_unit={yaw_unit}, "
          f"yaw_sign={yaw_sign}, yaw_offset={yaw_offset:+.3f} rad ({yaw_offset/math.pi:.2f}π), "
          f"mean_rotIoU={mean_iou:.3f} on {cnt} pairs")

    # 应用到全部 GT，写出标准化 infos
    infos_out=[]
    for info in infos:
        info = dict(info)
        ann = dict(info['annos'])
        G = np.asarray(ann.get('gt_boxes_lidar', []), float)
        if G.size>0:
            ann['gt_boxes_lidar'] = apply_combo(G, dim_swap=dim_swap, yaw_unit=yaw_unit, yaw_sign=yaw_sign, yaw_offset=yaw_offset)
        info['annos'] = ann
        infos_out.append(info)

    pickle.dump(infos_out, open(args.out_infos,'wb'))
    print("[ok] wrote normalized infos:", args.out_infos)

if __name__ == "__main__":
    main()
