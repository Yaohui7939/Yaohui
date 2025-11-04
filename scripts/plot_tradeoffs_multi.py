import os, glob, re, math, datetime as dt
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"
NOW = dt.datetime.now().strftime("%Y%m%d-%H%M")
OUT = os.path.join(ROOT, "reports", f"tradeoff_{NOW}")
os.makedirs(OUT, exist_ok=True)

def fps(sec): 
    try:
        return 0.0 if not sec or float(sec)<=0 else 1.0/float(sec)
    except: 
        return 0.0

def find_logs():
    pats = [
        f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_*/eval/*/val/default/log_eval_*.txt",
        f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_*/eval/*/val/default/log_test.txt",
        f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_*/eval/*/val/default/log_eval_*.txt",
        f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_*/eval/*/val/default/log_test.txt",
    ]
    out = []
    for p in pats:
        out += glob.glob(p)
    return sorted(out)

def parse_tag(path):
    # 例：.../cmp_pillars_s0.05_n0.7/eval/... 或 cmp_pillars_s0.05_n0.7_k300/...
    tagm = re.search(r"/(cmp_[^/]+)/eval/", path)
    tag = tagm.group(1) if tagm else "cmp"
    ms = re.search(r"_s([0-9.]+)", tag)
    mn = re.search(r"_n([0-9.]+)", tag)
    mk = re.search(r"_k(\d+)", tag)
    score = float(ms.group(1)) if ms else None
    nms_t = float(mn.group(1)) if mn else None
    k = int(mk.group(1)) if mk else None
    model = ("PointPillars" if ("pointpillars" in path or "_pp_" in tag or "_pillars_" in tag)
             else "PointRCNN")
    return model, tag, score, nms_t, k

def parse_metrics(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()

    def f1(p, d=None):
        m = re.search(p, txt)
        return float(m.group(1)) if m else d

    def ints3(p):
        m = re.search(p, txt)
        return tuple(map(int, m.groups())) if m else None

    # 延迟
    lat = f1(r"sec_per_example:\s*([0-9.]+)\s*second")

    # 召回（RCNN）
    rec = f1(r"recall_rcnn_0\.3:\s*([0-9.]+)")

    # 解析 TP/GT（来自进度条一行： recall_0.3=(roi_tp, rcnn_tp) / GT）
    tp_tuple = ints3(r"recall_0\.3=\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*/\s*(\d+)")
    rcnn_tp = tp_tuple[1] if tp_tuple else None
    gt = tp_tuple[2] if tp_tuple else None

    # Total detections（优先读“Total detections: 60000”，否则 Frames×AvgPred）
    total_det = None
    m = re.search(r"Total detections:\s*(\d+)", txt)
    if m:
        total_det = int(m.group(1))
    else:
        mF = re.search(r"Frames:\s*(\d+)", txt)
        mA = re.search(r"Average predicted number of objects\(\d+ samples\):\s*([0-9.]+)", txt)
        if mF and mA:
            total_det = int(round(float(mF.group(1)) * float(mA.group(1))))

    # 若找不到 tp，但有 recall 和 GT，也可回推
    if (rcnn_tp is None) and (rec is not None) and (gt is not None):
        rcnn_tp = int(round(rec * gt))

    prec = (float(rcnn_tp) / float(total_det)) if (rcnn_tp is not None and total_det) else None

    return dict(lat=lat, fps=fps(lat), rec=rec, prec=prec, tp=rcnn_tp, gt=gt, det=total_det)

# 收集点
rows = []
for p in find_logs():
    model, tag, s, n, k = parse_tag(p)
    m = parse_metrics(p)
    rows.append(dict(model=model, tag=tag, score=s, nms=n, k=k, **m, path=p))

# 打印检查
print("== Found runs ==")
for r in rows:
    print(f"[{r['model']}] {r['tag']} | score={r['score']} nms={r['nms']} k={r['k']} | "
          f"lat={r['lat']}s fps={r['fps']:.2f} | rec@0.3={None if r['rec'] is None else round(r['rec']*100,2)}% | "
          f"prec@0.3={None if r['prec'] is None else round(r['prec']*100,4)}% | tp={r['tp']} gt={r['gt']} det={r['det']}")

# 按模型聚合
by_model = {}
for r in rows:
    by_model.setdefault(r["model"], []).append(r)

# === 图1：Accuracy(≈Precision@0.3) – Latency（横=准确度，纵=延迟） ===
plt.figure(figsize=(9,6))
has_line=False
for model, pts in by_model.items():
    pts = [p for p in pts if p["prec"] is not None and p["lat"]]
    if not pts: continue
    pts.sort(key=lambda x: x["prec"])  # 按精度递增连线
    xs = [max(p["prec"]*100, 1e-6) for p in pts]  # 百分比；>=1e-6 防 log(0)
    ys = [p["lat"] for p in pts]
    plt.plot(xs, ys, marker="o", label=model)
    has_line=True
plt.xscale("log")
plt.xlabel("Accuracy ≈ Precision@IoU=0.3  (log scale, %)")
plt.ylabel("Latency (s / frame)")
plt.title("Accuracy–Latency Trade-off")
plt.grid(True, which="both", alpha=0.3)
if has_line: plt.legend()
p1 = os.path.join(OUT, "fig1_accuracy_latency_log.png")
plt.tight_layout(); plt.savefig(p1, dpi=200)

# === 图2：Recall – Latency ===
plt.figure(figsize=(9,6))
has_line=False
for model, pts in by_model.items():
    pts = [p for p in pts if p["rec"] is not None and p["lat"]]
    if not pts: continue
    pts.sort(key=lambda x: x["rec"])
    xs = [p["rec"]*100 for p in pts]
    ys = [p["lat"] for p in pts]
    plt.plot(xs, ys, marker="o", label=model)
    has_line=True
plt.xlabel("Recall @ IoU=0.3 (%)")
plt.ylabel("Latency (s / frame)")
plt.title("Recall–Latency Trade-off")
plt.grid(True, alpha=0.3)
if has_line: plt.legend()
p2 = os.path.join(OUT, "fig2_recall_latency.png")
plt.tight_layout(); plt.savefig(p2, dpi=200)

# === 图3：FPS – Precision（速度–准确度） ===
plt.figure(figsize=(9,6))
has_line=False
for model, pts in by_model.items():
    pts = [p for p in pts if p["prec"] is not None and p["fps"] is not None]
    if not pts: continue
    pts.sort(key=lambda x: x["prec"])
    xs = [max(p["prec"]*100, 1e-6) for p in pts]
    ys = [p["fps"] for p in pts]
    plt.plot(xs, ys, marker="o", label=model)
    has_line=True
plt.xscale("log")
plt.xlabel("Accuracy ≈ Precision@IoU=0.3  (log scale, %)")
plt.ylabel("FPS (frames / s)")
plt.title("Speed–Accuracy (Precision)")
plt.grid(True, which="both", alpha=0.3)
if has_line: plt.legend()
p3 = os.path.join(OUT, "fig3_fps_precision_log.png")
plt.tight_layout(); plt.savefig(p3, dpi=200)

# === 导出 CSV ===
import csv
csv_path = os.path.join(OUT, "points.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model","tag","score","nms","k","latency_s","fps","recall_0.3","precision_0.3","tp","gt","total_det","log_path"])
    for r in rows:
        w.writerow([r["model"],r["tag"],r["score"],r["nms"],r["k"],
                    r["lat"],r["fps"],r["rec"],r["prec"],r["tp"],r["gt"],r["det"],r["path"]])

# === 摘要 README ===
open(os.path.join(OUT, "README.md"),"w").write(
f"""# Trade-off Curves — PointPillars vs PointRCNN
输出目录：{OUT}

生成文件：
- {os.path.basename(p1)}
- {os.path.basename(p2)}
- {os.path.basename(p3)}
- points.csv（原始点）

> Precision≈TP/预测总数（基于日志中的 TP、Frames×AvgPred），IoU=0.3。
> 横轴对数是为了在低精度段也看得见差异。建议通过调高 score、减小 K（NMS_POST_MAXSIZE）联合调参，得到更高精度、更低延迟的折中。
""")
print("Saved to:", OUT)
