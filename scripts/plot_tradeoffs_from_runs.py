import os, glob, re, math, csv, datetime as dt
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"
NOW = dt.datetime.now().strftime("%Y%m%d-%H%M")
OUT = os.path.join(ROOT, "reports", f"tradeoff_{NOW}")
os.makedirs(OUT, exist_ok=True)

# ---------- helpers ----------
def find_logs():
    pats = [
        f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_*/eval/*/val/default/log_eval_*.txt",
        f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_*/eval/*/val/default/log_eval_*.txt",
    ]
    files = []
    for p in pats: files += glob.glob(p)
    files = sorted(files, key=os.path.getmtime)
    if not files:
        raise SystemExit("[ERR] 没找到可用日志：请先跑一次 cmp_* 评测（Pillars、PRCNN 至少各一条）。")
    return files

def model_from_path(p):
    if "pointpillars" in p or "PointPillar" in p: return "PointPillars"
    if "pointrcnn"    in p or "PointRCNN"   in p: return "PointRCNN"
    return "Unknown"

def score_from_tag(txt):
    # 从 extra_tag 或文件夹名里抓 score=0.xx
    m = re.search(r"extra_tag\s+\S*?s([0-9.]+)", txt)
    if not m:
        m = re.search(r"/cmp_[^/]*?s([0-9.]+)/", txt)
    return float(m.group(1)) if m else None

def parse_log(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()

    # 1) latency(s/frame)
    sec = None
    m = re.search(r"sec_per_example:\s*([0-9.]+)\s*second", txt)
    if m: sec = float(m.group(1))

    # 2) recall@0.3
    recall = None
    m = re.search(r"recall_rcnn_0\.3:\s*([0-9.]+)", txt)
    if m: recall = float(m.group(1)) * 100.0  # to %

    # 3) 进度条行里有 TP 和 GT:  recall_0.3=(tp, tp) / GT
    tp, gt = None, None
    m = re.search(r"recall_0\.3=\((\d+),\s*(\d+)\)\s*/\s*(\d+)", txt)
    if m:
        # 第二个数字是 RCNN 命中
        tp = int(m.group(2))
        gt = int(m.group(3))

    # 4) 平均每帧预测数 & 帧数（用于 FPPI / 精度）
    frames, avg_pred = None, None
    m = re.search(r"Average predicted number of objects\((\d+)\s*samples\):\s*([0-9.]+)", txt)
    if m:
        frames   = int(m.group(1))
        avg_pred = float(m.group(2))

    # 5) 备用：如果日志尾部有 Frames / Total detections
    if frames is None:
        m = re.search(r"Frames:\s*(\d+)", txt)
        if m: frames = int(m.group(1))
    total_det = None
    m = re.search(r"Total detections:\s*(\d+)", txt)
    if m: total_det = int(m.group(1))

    # —— 推导缺失量 —— #
    # 若 GT 缺失但 recall 存在，且进度条未捕获：没法稳妥恢复 GT，就只画不依赖 TP/GT 的图
    # 若 avg_pred 缺失但 total_det 和 frames 都有，则 avg_pred = total_det / frames
    if avg_pred is None and (total_det is not None and frames is not None and frames>0):
        avg_pred = total_det / frames

    # 从 recall 和 GT 反推 TP（避免舍入，按四舍五入取整）
    if (tp is None or gt is None) and (recall is not None and gt is not None):
        tp = int(round((recall/100.0) * gt))

    # 计算 precision、FPPI（都需要 TP、frames、avg_pred）
    precision, fppi = None, None
    if tp is not None and frames and frames>0 and avg_pred is not None:
        total_pred = avg_pred * frames
        if total_pred > 0:
            precision = tp / total_pred * 100.0  # %
        # FPPI = 每帧假阳性 = 每帧预测 - 每帧真阳性
        fppi = max(avg_pred - (tp/frames), 0.0)

    # 自检：用 tp/gt 反算 recall，看是否与日志一致（允许 0.5% 误差）
    warn = None
    if tp is not None and gt:
        rec2 = tp/gt*100.0
        if recall is not None and abs(rec2 - recall) > 0.5:
            warn = f"[WARN] recall mismatch: parsed {recall:.2f}% vs recomputed {rec2:.2f}% (from TP/GT)"

    return {
        "path": path,
        "model": model_from_path(path),
        "score": score_from_tag(txt),
        "latency_s": sec,
        "recall@0.3_%": recall,
        "tp": tp, "gt": gt,
        "frames": frames, "avg_pred": avg_pred,
        "precision@0.3_%": precision,
        "fppi": fppi,
        "warn": warn
    }

# ---------- collect ----------
rows = [parse_log(p) for p in find_logs()]

# ---------- 导出 CSV（方便你肉眼核对） ----------
csv_path = os.path.join(OUT, "compare_points.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=[
        "model","score","latency_s","recall@0.3_%","precision@0.3_%","fppi",
        "frames","avg_pred","tp","gt","path"
    ])
    w.writeheader()
    for r in rows: w.writerow({k:r.get(k) for k in w.fieldnames})

# ---------- 画图 ----------
def split_by_model(rows):
    A = [r for r in rows if r["model"]=="PointPillars"]
    B = [r for r in rows if r["model"]=="PointRCNN"]
    return A,B

A,B = split_by_model(rows)

def scatter_xy(rows, xk, yk, title, xl, yl, outname, xlog=False, ylog=False, ann=False):
    plt.figure(figsize=(12,7))
    any_point=False
    for group,lab in [(A,"PointPillars"), (B,"PointRCNN")]:
        xs, ys, labs = [], [], []
        for r in group:
            x=r.get(xk); y=r.get(yk)
            if x is None or y is None: continue
            xs.append(x); ys.append(y); labs.append(f"{lab}@s={r.get('score')}")
        if xs:
            any_point=True
            plt.scatter(xs, ys, label=lab)
            if ann:
                for x,y,t in zip(xs,ys,labs):
                    plt.annotate(t, (x,y), textcoords="offset points", xytext=(4,4), fontsize=9)
    plt.title(title); plt.xlabel(xl); plt.ylabel(yl)
    if xlog: plt.xscale("log")
    if ylog: plt.yscale("log")
    if any_point: plt.legend()
    plt.grid(True, alpha=0.3)
    figp = os.path.join(OUT, outname)
    plt.savefig(figp, bbox_inches="tight", dpi=140)
    plt.close()
    return any_point, figp

ok1, p1 = scatter_xy(rows, "precision@0.3_%", "latency_s",
                     "Accuracy–Latency", "Precision @IoU=0.3 (%) [log]",
                     "Latency (s/frame)", "acc_latency.png", xlog=True)

ok2, p2 = scatter_xy(rows, "precision@0.3_%", "recall@0.3_%",
                     "Precision–Recall", "Precision @IoU=0.3 (%) [log]",
                     "Recall @IoU=0.3 (%)", "pr_scatter.png", xlog=True)

ok3, p3 = scatter_xy(rows, "fppi", "recall@0.3_%",
                     "Recall–FPPI", "FPPI (false positives / image)  [log]",
                     "Recall @IoU=0.3 (%)", "recall_fppi.png", xlog=True)

ok4, p4 = scatter_xy(rows, "recall@0.3_%", "latency_s",
                     "Recall–Latency", "Recall @IoU=0.3 (%)",
                     "Latency (s/frame)", "recall_latency.png", ann=True)

print("== 导出 ==")
print("CSV:", csv_path)
for ok,pp in [(ok1,p1),(ok2,p2),(ok3,p3),(ok4,p4)]:
    print("FIG:" if ok else "[SKIP] FIG:", pp)
print("输出目录：", OUT)
# 打印任何自检警告
for r in rows:
    if r.get("warn"): print(r["warn"], "->", r["path"])
