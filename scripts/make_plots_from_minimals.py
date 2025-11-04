# scripts/make_plots_from_minimals.py
import os, glob, json, csv, math, datetime as dt
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"
NOW  = dt.datetime.now().strftime("%Y%m%d-%H%M")
OUT  = os.path.join(ROOT, "reports", f"tradeoff_{NOW}")
os.makedirs(OUT, exist_ok=True)

# 1) 收集 minimal_metrics.json
records = []
for j in glob.glob(f"{ROOT}/output/**/eval/**/val/**/minimal_metrics.json", recursive=True):
    with open(j, 'r', encoding='utf-8') as f:
        d = json.load(f)
    d['precision_pct'] = 100.0 * (d.get('tp_03',0)) / max(1, d.get('pred_total',0))
    d['recall_pct']    = float(d.get('recall_03_percent', 0.0))
    d['model_tag']     = ("PointPillars" if "PointPillar" in d.get('model',"") else
                          "PointRCNN"    if "PointRCNN" in d.get('model',"") else d.get('model',""))
    records.append(d)

if not records:
    raise SystemExit("[ERR] 没找到 minimal_metrics.json，请先按步骤 B 跑评测。")

# 2) 汇总到 compare_points.csv
CSV = os.path.join(OUT, "compare_points.csv")
cols = ["model_tag","score_thresh","precision_pct","recall_pct","fppi","sec_per_example",
        "frames","gt_03","tp_03","pred_total","tag","epoch","nms_thresh"]
with open(CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in records:
        row = {k: r.get(k, None) for k in cols}
        w.writerow(row)

# 3) 画图
def split_by_model(rows):
    A = [r for r in rows if r["model_tag"].startswith("PointPillar")]
    B = [r for r in rows if r["model_tag"].startswith("PointRCNN")]
    return A, B

# 读回
import pandas as pd
df = pd.read_csv(CSV)

def plot_acc_latency():
    plt.figure(figsize=(12,7))
    for name, g in df.groupby("model_tag"):
        plt.scatter(g["precision_pct"], g["sec_per_example"], label=name)
        for _, r in g.iterrows():
            plt.text(r["precision_pct"], r["sec_per_example"], f"s={r['score_thresh']}", fontsize=8)
    plt.xscale("log"); plt.xlabel("Precision@IoU=0.3 (%) [log]")
    plt.ylabel("Latency (s/frame)"); plt.title("Accuracy–Latency")
    plt.legend(); plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.savefig(os.path.join(OUT,"acc_latency.png"), dpi=180, bbox_inches="tight"); plt.close()

def plot_pr():
    plt.figure(figsize=(12,7))
    for name, g in df.groupby("model_tag"):
        plt.plot(g["precision_pct"], g["recall_pct"], "o-", label=name)
    plt.xscale("log"); plt.xlabel("Precision@IoU=0.3 (%) [log]")
    plt.ylabel("Recall@IoU=0.3 (%)"); plt.title("Precision–Recall")
    plt.legend(); plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.savefig(os.path.join(OUT,"pr_curve.png"), dpi=180, bbox_inches="tight"); plt.close()

def plot_recall_fppi():
    plt.figure(figsize=(12,7))
    for name, g in df.groupby("model_tag"):
        plt.plot(g["fppi"].clip(lower=1e-3), g["recall_pct"], "o-", label=name)
    plt.xscale("log"); plt.xlabel("FPPI (false positives / image) [log]")
    plt.ylabel("Recall@IoU=0.3 (%)"); plt.title("Recall–FPPI")
    plt.legend(); plt.grid(True, which="both", ls="--", alpha=0.4)
    plt.savefig(os.path.join(OUT,"recall_fppi.png"), dpi=180, bbox_inches="tight"); plt.close()

def plot_recall_latency():
    plt.figure(figsize=(12,7))
    for name, g in df.groupby("model_tag"):
        plt.plot(g["recall_pct"], g["sec_per_example"], "o-", label=name)
        for _, r in g.iterrows():
            plt.text(r["recall_pct"], r["sec_per_example"], f"s={r['score_thresh']}", fontsize=8)
    plt.xlabel("Recall@IoU=0.3 (%)"); plt.ylabel("Latency (s/frame)")
    plt.title("Recall–Latency"); plt.legend(); plt.grid(True, ls="--", alpha=0.4)
    plt.savefig(os.path.join(OUT,"recall_latency.png"), dpi=180, bbox_inches="tight"); plt.close()

plot_acc_latency(); plot_pr(); plot_recall_fppi(); plot_recall_latency()
print("== 导出 ==")
print("CSV:", CSV)
for f in ["acc_latency.png","pr_curve.png","recall_fppi.png","recall_latency.png"]:
    print("FIG:", os.path.join(OUT,f))
print("输出目录：", OUT)
