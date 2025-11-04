import os, glob, csv, matplotlib.pyplot as plt

ROOT="/home/yaohui/OpenPCDet"
outdir=sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)[-1]
csv_path=os.path.join(outdir,"compare_points.csv")
assert os.path.exists(csv_path), f"CSV not found: {csv_path}"

def fnum(x):
    try:
        s=str(x).strip()
        if s=="" or s.lower()=="none": return None
        return float(s)
    except: return None

rows=[]
with open(csv_path, newline='', encoding='utf-8') as f:
    r=csv.DictReader(f)
    for d in r:
        rows.append({
            "model": d.get("model") or d.get("Model") or "Unknown",
            "recall": fnum(d.get("recall@0.3_%") or d.get("recall")),
            "precision": fnum(d.get("precision@0.3_%") or d.get("precision")),
            "sec": fnum(d.get("latency_s") or d.get("latency")),
        })

models=sorted({r["model"] for r in rows})

def plot_latency_vs(metric_key, ylabel, outfile):
    plt.figure(figsize=(10,6))
    for m in models:
        pts=[(r["sec"], r[metric_key]) for r in rows
             if r["model"]==m and (r["sec"] is not None and r["sec"]>0) and (r[metric_key] is not None)]
        if not pts: continue
        xs,ys=zip(*sorted(pts))
        plt.plot(xs, ys, marker='o', label=m)
    plt.xscale('log')
    plt.xlabel("Latency (s/frame) [log]")
    plt.ylabel(ylabel)
    plt.grid(True, ls='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, outfile), dpi=160)
    plt.close()

# 1) Recall–Latency  ->  Latency 在 x，Recall 在 y（覆盖原文件名）
plot_latency_vs("recall", "Recall @IoU=0.3 (%)", "recall_latency.png")

# 2) Accuracy–Latency ->  Latency 在 x，Precision 在 y（覆盖原文件名）
#    只画 precision 有值的点
plot_latency_vs("precision", "Precision @IoU=0.3 (%)", "acc_latency.png")

print("Saved to:", outdir)
