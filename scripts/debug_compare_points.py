import os, glob, csv
ROOT = "/home/yaohui/OpenPCDet"
trade_dirs = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
if not trade_dirs: raise SystemExit("No reports/tradeoff_* found.")
outdir = trade_dirs[-1]
csv_path = os.path.join(outdir, "compare_points.csv")
print("[CSV]", csv_path)

def fnum(x):
    try:
        s = str(x).strip()
        if s == "" or s.lower()=="none": return None
        return float(s)
    except: return None

rows=[]
with open(csv_path,"r",encoding="utf-8") as f:
    for d in csv.DictReader(f):
        rows.append({
            "model": (d.get("model") or d.get("Model") or "").strip(),
            "rec":   fnum(d.get("recall@0.3_%") or d.get("recall_%") or d.get("recall")),
            "pre":   fnum(d.get("precision@0.3_%") or d.get("precision_%") or d.get("precision")),
            "lat":   fnum(d.get("latency_s") or d.get("sec_per_frame") or d.get("latency") or d.get("sec")),
            "fppi":  fnum(d.get("fppi") or d.get("avg_pred") or d.get("detections_per_frame")),
            "tp":    fnum(d.get("tp") or d.get("tp_03") or d.get("tp@0.3")),
            "gt":    fnum(d.get("gt") or d.get("gt_03") or d.get("gt@0.3")),
            "pred_total": fnum(d.get("pred_total")),
            "frames": fnum(d.get("frames")),
        })

# 如果 precision 缺，用 tp/pred_total*100 兜底
for r in rows:
    if r["pre"] is None:
        pt = r["pred_total"]
        if pt is None and r["frames"] and r["fppi"] is not None:
            pt = r["frames"] * r["fppi"]
        if r["tp"] is not None and pt and pt>0:
            r["pre"] = 100.0 * r["tp"]/pt

def stat(name, xs):
    xs = [x for x in xs if x is not None]
    pos = [x for x in xs if x>0]
    print(f"[{name}] count={len(xs)}, >0={len(pos)}",
          ("" if not pos else f" min>0={min(pos):.6g}, max={max(pos):.6g}"))

print("== 可用于三张图的数据有效性 ==")
stat("Recall (%)", [r["rec"] for r in rows])
stat("Latency (s)", [r["lat"] for r in rows])
stat("Precision (%)", [r["pre"] for r in rows])
stat("FPPI", [r["fppi"] for r in rows])

# 各图有效点数
rl = sum(1 for r in rows if (r["rec"] is not None and r["lat"] is not None))
rf = sum(1 for r in rows if (r["rec"] is not None and r["fppi"] is not None and r["fppi"]>0))
al = sum(1 for r in rows if (r["pre"] is not None and r["pre"]>0 and r["lat"] is not None))
print(f"\n[有效点数] recall–latency={rl}, recall–FPPI={rf}, precision–latency={al}")

# 打印可能的问题行（pre<=0 或 fppi<=0）
bad_pre = [r for r in rows if (r["pre"] is None or r["pre"]<=0)]
bad_fppi = [r for r in rows if (r["fppi"] is None or r["fppi"]<=0)]
print(f"\n[precision<=0 或缺失] {len(bad_pre)} 行（显示前 5 行）")
for r in bad_pre[:5]:
    print(" -", r["model"], "pre=", r["pre"], "tp=",r["tp"], "pred_total=",r["pred_total"], "frames=",r["frames"], "fppi=",r["fppi"])

print(f"\n[FPPI<=0 或缺失] {len(bad_fppi)} 行（显示前 5 行）")
for r in bad_fppi[:5]:
    print(" -", r["model"], "fppi=", r["fppi"], "avg_pred/pred_total/frames=", r["fppi"], r["pred_total"], r["frames"])
