import os, glob, csv

ROOT = "/home/yaohui/OpenPCDet"
trade_dirs = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
if not trade_dirs: raise SystemExit("No reports/tradeoff_* found.")
outdir = trade_dirs[-1]
csv_in  = os.path.join(outdir, "compare_points.csv")
csv_out = os.path.join(outdir, "compare_points_plus.csv")
gt_file = os.path.join(ROOT, "reports", "GT_total_in_range.txt")
if not os.path.exists(csv_in): raise SystemExit(f"CSV not found: {csv_in}")
if not os.path.exists(gt_file): raise SystemExit(f"GT file not found: {gt_file}. 先运行 gt_total_from_infos.py")

GT_TOTAL = int(open(gt_file).read().strip())

def fnum(x):
    try:
        s = str(x).strip()
        if s=="" or s.lower()=="none": return None
        return float(s)
    except: return None

with open(csv_in,"r",encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
hdr = list(rows[0].keys())
for k in ["tp","gt","pred_total","precision@0.3_%"]:
    if k not in hdr: hdr.append(k)

out = []
ok=miss=0
for d in rows:
    # recall 是百分数
    r_pct = fnum(d.get("recall@0.3_%"))
    frames = fnum(d.get("frames"))
    fppi   = fnum(d.get("fppi"))
    pred_total = fnum(d.get("pred_total"))
    if pred_total is None and frames and fppi is not None:
        pred_total = frames * fppi

    tp = None
    if r_pct is not None:
        tp = round(GT_TOTAL * (r_pct/100.0))

    prec = None
    if tp is not None and pred_total and pred_total>0:
        prec = 100.0 * tp / pred_total
        ok += 1
    else:
        miss += 1

    d["tp"] = "" if tp is None else str(int(tp))
    d["gt"] = str(GT_TOTAL)
    d["pred_total"] = "" if pred_total is None else f"{pred_total:.0f}"
    d["precision@0.3_%"] = "" if prec is None else f"{prec:.6f}"
    out.append(d)

with open(csv_out,"w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=hdr)
    w.writeheader()
    w.writerows(out)

print(f"[OK] 写出: {csv_out}")
print(f"[统计] precision 可计算行: {ok}, 缺失: {miss}, 使用 GT_total={GT_TOTAL}")
