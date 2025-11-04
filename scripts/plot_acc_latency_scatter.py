import os, glob, csv, math
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"
trade_dirs = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
if not trade_dirs: raise SystemExit("No reports/tradeoff_* found.")
outdir = trade_dirs[-1]
csv_path = os.path.join(outdir, "compare_points.csv")
assert os.path.exists(csv_path), f"CSV not found: {csv_path}"

def fnum(x):
    try:
        s = str(x).strip()
        if s == "" or s.lower() == "none": return None
        return float(s)
    except: return None

# 读取
rows=[]
with open(csv_path, "r", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for d in r:
        rows.append({
            "model": (d.get("model") or d.get("Model") or "").strip(),
            "score": fnum(d.get("score") or d.get("score_th") or d.get("Score")),
            "lat":   fnum(d.get("latency_s") or d.get("sec") or d.get("latency")),
            "pre":   fnum(d.get("precision@0.3_%") or d.get("precision") or d.get("pre")),
        })

# 分模型收集散点
by_model = {}
for r in rows:
    if r["model"] and r["lat"] and (r["pre"] is not None):
        by_model.setdefault(r["model"], []).append(r)

fig, ax = plt.subplots(figsize=(10,6))
for m, pts in by_model.items():
    xs = [p["lat"] for p in pts]
    ys = [p["pre"] for p in pts]
    ax.scatter(xs, ys, s=28, alpha=0.8, label=m)

ax.set_xscale("log")
ax.set_xlabel("Latency (s/frame) [log]")
ax.set_ylabel("Precision @IoU=0.3 (%)")
ax.grid(True, which="both", linestyle="--", alpha=0.35)
ax.legend()

# —— 标注两个“工作点”：PointRCNN@0.3、PointPillars@0.1（若缺失则跳过）——
targets = {
    "PointRCNN":    0.30,
    "PointPillars": 0.10,
}
for model, s_tar in targets.items():
    pts = by_model.get(model, [])
    if not pts: continue
    # 选 score 最接近目标阈值的点
    pts_scored = [p for p in pts if p["score"] is not None]
    if not pts_scored: continue
    best = min(pts_scored, key=lambda p: abs(p["score"] - s_tar))
    x, y = best["lat"], best["pre"]
    if x is None or y is None: continue
    ax.scatter([x],[y], s=180, marker="*", edgecolor="black", linewidths=1.2, zorder=5)
    ax.annotate(f"{model}@s={best['score']:.2f}",
                xy=(x,y), xytext=(10,8), textcoords="offset points",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

out = os.path.join(outdir, "acc_latency_scatter.png")
plt.tight_layout()
plt.savefig(out, dpi=160)
print(f"[OK] saved: {out}")
