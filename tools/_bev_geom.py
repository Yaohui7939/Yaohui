import math

def _poly_area(pts):
    if len(pts) < 3: return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1,y1 = pts[i]
        x2,y2 = pts[(i+1)%len(pts)]
        a += x1*y2 - x2*y1
    return a * 0.5  # 可正可负，符号代表方向

def _ensure_ccw(pts):
    # 方向为顺时针(面积<0)时，反转为 CCW
    if _poly_area(pts) < 0:
        pts = list(pts)[::-1]
    return pts

def _rect_corners_ccw(x,y,dx,dy,yaw):
    c,s = math.cos(yaw), math.sin(yaw)
    hx,hy = dx/2.0, dy/2.0
    # 先按常见的顺时针生成，再统一转成 CCW
    pts = [(+hx,+hy),(+hx,-hy),(-hx,-hy),(-hx,+hy)]
    out = []
    for px,py in pts:
        out.append((c*px - s*py + x, s*px + c*py + y))
    return _ensure_ccw(out)

def _intersect_poly(subject, clipper):
    # Sutherland–Hodgman，要求两个多边形均为 CCW
    def inside(p, a, b):
        # 以有向边 a->b，点 p 在左侧(含边上)为 inside
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= -1e-12
    def compute_inter(a, b, p, q):
        # ab 与 pq 的交点（两条线，非线段），再由 inside 逻辑裁剪决定是否用到
        ax,ay = a; bx,by = b; px,py = p; qx,qy = q
        A1 = by - ay; B1 = ax - bx; C1 = A1*ax + B1*ay
        A2 = qy - py; B2 = px - qx; C2 = A2*px + B2*py
        det = A1*B2 - A2*B1
        if abs(det) < 1e-12:
            return b  # 近似平行，退化
        x = (B2*C1 - B1*C2) / det
        y = (A1*C2 - A2*C1) / det
        return (x,y)

    subject = _ensure_ccw(subject)
    clipper = _ensure_ccw(clipper)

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

def obb_bev_iou(px, py, pdx, pdy, pyaw, gx, gy, gdx, gdy, gyaw):
    Pc = _rect_corners_ccw(px,py,pdx,pdy,pyaw)
    Gc = _rect_corners_ccw(gx,gy,gdx,gdy,gyaw)
    inter_poly = _intersect_poly(Pc, Gc)
    inter = abs(_poly_area(inter_poly))
    ap = abs(_poly_area(Pc))
    ag = abs(_poly_area(Gc))
    union = ap + ag - inter + 1e-8
    return inter / union
