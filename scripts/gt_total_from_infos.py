import os, pickle, glob

ROOT = "/home/yaohui/OpenPCDet"
INFO_CANDS = [
    f"{ROOT}/data/custom_infos/infos_val.pkl",
    f"{ROOT}/data/custom_infos/infos_val_mini.pkl",
    f"{ROOT}/data/nuscenes/infos_val.pkl",
    f"{ROOT}/data/nuscenes/infos_val_mini.pkl",
]
RANGE = [0, -40, -3, 70.4, 40, 1]
CLSES = {"Car","Pedestrian"}

def in_range(box):
    # 以 box 中心过滤（与我们 recall 的实现一致的近似）
    x,y,z = float(box[0]), float(box[1]), float(box[2])
    x1,y1,z1,x2,y2,z2 = RANGE
    return (x>=x1 and x<=x2) and (y>=y1 and y<=y2) and (z>=z1 and z<=z2)

def load_infos():
    for p in INFO_CANDS:
        if os.path.exists(p):
            with open(p, "rb") as f:
                try:
                    return p, pickle.load(f)
                except Exception:
                    pass
    raise SystemExit("[ERR] 找不到 infos_val*.pkl，请告诉我你实际用的是哪个 infos 路径。")

info_path, infos = load_infos()
gt_total = 0
for item in infos:
    names = item.get("gt_names") or item.get("name") or []
    boxes = item.get("gt_boxes") or item.get("boxes") or []
    for n,b in zip(names, boxes):
        if n in CLSES and in_range(b):
            gt_total += 1

print(f"[OK] info文件: {info_path}")
print(f"GT_total_in_range={gt_total}")
# 同时把结果写到一个固定位置，供后续脚本读取
outp = f"{ROOT}/reports/GT_total_in_range.txt"
os.makedirs(os.path.dirname(outp), exist_ok=True)
open(outp,"w").write(str(gt_total))
print(f"[SAVE] {outp}")
