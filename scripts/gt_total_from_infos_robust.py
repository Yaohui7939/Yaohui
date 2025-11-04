import os, glob, pickle

ROOT = "/home/yaohui/OpenPCDet"
CANDS = [
    f"{ROOT}/data/custom_infos/infos_val.pkl",
    f"{ROOT}/data/custom_infos/infos_val_mini.pkl",
    f"{ROOT}/data/nuscenes/infos_val.pkl",
    f"{ROOT}/data/nuscenes/infos_val_mini.pkl",
]
RANGE = [0, -40, -3, 70.4, 40, 1]
KEEP = {"Car","Pedestrian"}
NAME_NORM = {"car":"Car","pedestrian":"Pedestrian"}

def in_range(box):
    x,y,z = float(box[0]), float(box[1]), float(box[2])
    x1,y1,z1,x2,y2,z2 = RANGE
    return (x1<=x<=x2) and (y1<=y<=y2) and (z1<=z<=z2)

def iter_pairs(item):
    # 尝试各种布局
    if not isinstance(item, dict): return
    # 顶层
    names = item.get("gt_names") or item.get("name") or item.get("names")
    boxes = item.get("gt_boxes") or item.get("gt_boxes_lidar") or item.get("boxes")
    if names is not None and boxes is not None:
        yield names, boxes
    # annos 内
    a = item.get("annos")
    if isinstance(a, dict):
        names = a.get("gt_names") or a.get("name") or a.get("names")
        boxes = a.get("gt_boxes_lidar") or a.get("gt_boxes") or a.get("boxes")
        if names is not None and boxes is not None:
            yield names, boxes

def load_infos():
    for p in CANDS:
        if os.path.exists(p):
            with open(p,"rb") as f:
                try:
                    data = pickle.load(f)
                    return p, data
                except Exception:
                    pass
    raise SystemExit("[ERR] 找不到可用的 infos_val*.pkl")

p, infos = load_infos()
per_cls = {k:0 for k in KEEP}
total = 0
samples = 0
for it in infos:
    hit = False
    for names, boxes in iter_pairs(it):
        hit = True
        for n,b in zip(names, boxes):
            key = NAME_NORM.get(str(n).strip().lower(), str(n))
            if key in KEEP and in_range(b):
                per_cls[key] += 1
                total += 1
    samples += 1

print(f"[OK] info文件: {p}, 样本数={samples}")
print("[GT计数] 分类别：", per_cls)
print(f"GT_total_in_range={total}")

outp = f"{ROOT}/reports/GT_total_in_range.txt"
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp,"w").write(str(total))
print(f"[SAVE] {outp}")
