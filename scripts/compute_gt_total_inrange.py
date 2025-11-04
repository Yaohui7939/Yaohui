import os, pickle, numpy as np, json

ROOT = "/home/yaohui/OpenPCDet"
INFO = os.path.join(ROOT, "data/custom_infos/infos_val.pkl")
RANGE = [0, -40, -3, 70.4, 40, 1]  # 你当前对比使用的范围
CLSES = {"Car","Pedestrian"}       # 你当前对比的类别

assert os.path.exists(INFO), f"missing: {INFO}"
D = pickle.load(open(INFO,'rb'))

def norm(s): 
    if isinstance(s, bytes): s = s.decode('utf-8', 'ignore')
    return str(s)

x1,y1,z1,x2,y2,z2 = RANGE
gt_total = 0
per_class = {c:0 for c in CLSES}

for it in D:
    ann = it.get("annos", {})
    boxes = ann.get("gt_boxes_lidar", None)
    names = ann.get("name", None)
    if boxes is None or names is None: 
        continue
    boxes = np.asarray(boxes)
    names = np.asarray([norm(x) for x in names])

    if boxes.ndim != 2 or boxes.shape[0] == 0:
        continue
    x,y,z = boxes[:,0], boxes[:,1], boxes[:,2]
    inr = (x>=x1)&(x<=x2)&(y>=y1)&(y<=y2)&(z>=z1)&(z<=z2)
    if not inr.any(): 
        continue
    sel_idx = np.where(inr)[0]
    sel_names = names[sel_idx]

    for c in CLSES:
        per_class[c] += int(np.sum(sel_names == c))
    gt_total += int(sel_idx.size)

os.makedirs(os.path.join(ROOT,"reports"), exist_ok=True)
out_txt  = os.path.join(ROOT,"reports","GT_total_in_range.txt")
out_json = os.path.join(ROOT,"reports","GT_total_in_range.json")
open(out_txt,"w",encoding="utf-8").write(str(gt_total)+"\n")
json.dump({"GT_total":gt_total,"per_class":per_class,"range":RANGE,"classes":sorted(list(CLSES))}, 
          open(out_json,"w",encoding="utf-8"), ensure_ascii=False, indent=2)

print(f"[OK] GT_total_in_range={gt_total}  per_class={per_class}  -> {out_txt}")
