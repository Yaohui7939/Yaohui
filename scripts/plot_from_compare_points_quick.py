import os, glob, csv, math
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"
trade_dirs = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
if not trade_dirs:
    raise SystemExit("No reports/tradeoff_* found.")
outdir = trade_dirs[-1]
csv_path = os.path.join(outdir, "compare_points.csv")
if not os.path.exists(csv_path):
    raise SystemExit(f"CSV not found: {csv_path}")

def fnum(x):
    try:
        s = str(x).strip()
        if s == "" or s.lower()=="none": return None
        return float(s)
    except: return None

def pick(d, *names):
    for n in names:
        if n in d and str(d[n]).strip()!="":
            v = fnum(d[n])
            if v is not None: return v
    return None

# 读并兜底推导 pre/fppi
rows=[]
with open(csv_path,"r",encoding="utf-8") as f:
    r = csv.DictReader(f)
    for d in r:
        m = (d.get("model") or d.get("Model") or "").strip()
        if not m: continue
        rec = pick(d,"recall@0.3_%","recall_%","recall")
        lat = pick(d,"latency_s","sec_per_frame","latency","sec")
        pre = pick(d,"precision@0.3_%","precision_%","precision")
        fppi= pick(d,"fppi","avg_pred","detections_per_frame")
        tp  = pick(d,"tp","tp_03","tp@0.3")
        gt  = pick(d,"gt","gt_03","gt@0.3")
        pred_total = pick(d,"pred_total")
        frames     = pick(d,"frames")
        if pre is None and tp is not None:
            if pred_total is None and frames and fppi is not None:
                pred_total = frames*fppi
            if pred_total and pred_total>0:
                pre = 100.0*tp/pred_total  # %
        rows.append({"model":m,"rec":rec,"lat":lat,"pre":pre,"fppi":fppi})

# 分组
by_model={}
for t in rows:
    by_model.setdefault(t["model"],[]).append(t)

def scatter_series(ax, data, xkey, ykey, label):
    pts=[(t[xkey],t[ykey]) for t in data if t[xkey] is not None and t[ykey] is not None and (xkey!="fppi" or t[xkey]>0)]
    if not pts: return False
    pts.sort(key=lambda p:p[0])
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    ax.scatter(xs,ys,s=28,label=label); ax.plot(xs,ys,linewidth=1)
    return True

# 1) recall–latency（你已验证OK，保留自适应）
fig=plt.figure(figsize=(10,6)); ax=fig.gca(); anyp=False
for m,data in by_model.items(): anyp|=scatter_series(ax,data,"rec","lat",m)
ax.set_xlabel("Recall @IoU=0.3 (%)"); ax.set_ylabel("Latency (s/frame)")
if anyp:
    allx=[t["rec"] for d in by_model.values() for t in d if t["rec"] is not None]
    ally=[t["lat"] for d in by_model.values() for t in d if t["lat"] is not None]
    ax.set_xlim(min(allx)*0.95, max(allx)*1.05); ax.set_ylim(0,max(ally)*1.15)
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,"recall_latency.png"),dpi=160)

# 2) recall–FPPI（对数轴 + 0→ε 容错）
# 收集所有正的 FPPI 来确定 ε
all_pos_fppi=[t["fppi"] for t in rows if t["fppi"] is not None and t["fppi"]>0]
eps = (min(all_pos_fppi)/10.0) if all_pos_fppi else 1e-6
# 将 fppi==0/None 的点映射到 eps，仅用于绘图
fig=plt.figure(figsize=(10,6)); ax=fig.gca(); anyp=False; zero_mapped=False
for m,data in by_model.items():
    dd=[]
    for t in data:
        fx=t["fppi"]; rx=t["rec"]; 
        if rx is None: continue
        if fx is None or fx<=0:
            fx=eps; zero_mapped=True
        dd.append({"fppi":fx,"rec":rx})
    anyp|=scatter_series(ax,dd,"fppi","rec",m)
ax.set_xlabel("FPPI (false positives / image)  [log]")
ax.set_ylabel("Recall @IoU=0.3 (%)")
ax.set_xscale("log")
if anyp:
    xs=[t["fppi"] for t in rows if t["fppi"] is not None and t["fppi"]>0] or [eps]
    ys=[t["rec"]  for t in rows if t["rec"]  is not None]
    ax.set_xlim(min(xs)*0.8, max(xs)*1.25); ax.set_ylim(0, max(ys)*1.15)
if zero_mapped:
    ax.text(0.02,0.02,"Note: FPPI=0 mapped to ε", transform=ax.transAxes)
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,"recall_fppi.png"),dpi=160)

# 3) precision–latency（完全数据自适应，无下限夹逼）
fig=plt.figure(figsize=(10,6)); ax=fig.gca(); anyp=False
for m,data in by_model.items():
    # 只保留 pre>0 的点；如果所有 pre<=0，则这条曲线跳过
    dd=[t for t in data if t["pre"] is not None and t["pre"]>0 and t["lat"] is not None]
    if not dd: continue
    dd.sort(key=lambda t:t["pre"])
    xs=[t["pre"] for t in dd]; ys=[t["lat"] for t in dd]
    ax.scatter(xs,ys,s=28,label=m); ax.plot(xs,ys,linewidth=1)
ax.set_xlabel("Precision @IoU=0.3 (%)  [log]")
ax.set_ylabel("Latency (s/frame)")
ax.set_xscale("log")
# 自适应 xlim/ylim
allx=[t["pre"] for t in rows if t["pre"] is not None and t["pre"]>0]
ally=[t["lat"] for t in rows if t["lat"] is not None]
if allx and ally:
    ax.set_xlim(min(allx)*0.8, max(allx)*1.25); ax.set_ylim(0, max(ally)*1.15)
else:
    ax.text(0.5,0.5,"No positive precision points", ha="center", transform=ax.transAxes)
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir,"acc_latency.png"),dpi=160)

print("Saved to:", outdir)
