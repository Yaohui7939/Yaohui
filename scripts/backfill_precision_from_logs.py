import os, glob, re, csv, math

ROOT = "/home/yaohui/OpenPCDet"
trade_dirs = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
if not trade_dirs: raise SystemExit("No reports/tradeoff_* found.")
outdir = trade_dirs[-1]
csv_in  = os.path.join(outdir, "compare_points.csv")
csv_out = os.path.join(outdir, "compare_points_plus.csv")
if not os.path.exists(csv_in): raise SystemExit(f"CSV not found: {csv_in}")

# 1) 建立 path->GT 字典（从日志里抓  recall_0.3=(x,y) / N ）
tuple_pat = re.compile(r"recall_0\.3=\(\s*\d+\s*,\s*\d+\s*\)\s*/\s*(\d+)")
gt_by_dir = {}

log_globs = [
    f"{ROOT}/output/training/**/cmp_*/eval/*/val/default/log_eval_*.txt",
    f"{ROOT}/output/training/**/cmp_*/eval/*/val/default/log_test*.txt",
    f"{ROOT}/output/training/**/cmp_*/eval/*/val/default/*.txt",
]
logs = []
for g in log_globs:
    logs += glob.glob(g, recursive=True)

for lp in logs:
    try:
        txt = open(lp, "r", encoding="utf-8", errors="ignore").read()
    except:
        continue
    m = tuple_pat.search(txt)
    if m:
        N = int(m.group(1))
        d = os.path.dirname(lp)  # default 目录
        # 取同一目录下出现的最大 GT（以防有多段日志）
        gt_by_dir[d] = max(gt_by_dir.get(d, 0), N)

def fnum(x):
    try:
        s = str(x).strip()
        if s=="" or s.lower()=="none": return None
        return float(s)
    except:
        return None

rows = list(csv.DictReader(open(csv_in, "r", encoding="utf-8")))
hdr = list(rows[0].keys())
for k in ["tp","gt","pred_total","precision@0.3_%"]:
    if k not in hdr: hdr.append(k)

ok = miss = 0
out = []
for d in rows:
    path = (d.get("path") or "").strip()
    # path 一般是 .../eval/epoch_X/val/default/log_eval_xxx.txt
    # 我们取它的目录作为 key
    key = os.path.dirname(path) if path else None
    GT = gt_by_dir.get(key) if key else None

    # recall 是百分数
    r_pct = fnum(d.get("recall@0.3_%"))
    frames = fnum(d.get("frames"))
    fppi   = fnum(d.get("fppi"))
    pred_total = fnum(d.get("pred_total"))
    if pred_total is None and frames and fppi is not None:
        pred_total = frames * fppi

    tp = None
    if r_pct is not None and GT:
        tp = round(GT * (r_pct/100.0))

    prec = None
    if tp is not None and pred_total and pred_total>0:
        prec = 100.0 * tp / pred_total
        ok += 1
    else:
        miss += 1

    d["tp"] = "" if tp is None else str(int(tp))
    d["gt"] = "" if GT is None else str(int(GT))
    d["pred_total"] = "" if pred_total is None else f"{pred_total:.0f}"
    d["precision@0.3_%"] = "" if prec is None else f"{prec:.6f}"
    out.append(d)

with open(csv_out,"w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=hdr)
    w.writeheader()
    w.writerows(out)

print(f"[OK] 写出: {csv_out}")
print(f"[统计] 成功计算 precision 的行: {ok}, 仍缺失: {miss}")
# 覆盖旧 CSV，方便后续脚本直接使用
import shutil
shutil.copy(csv_out, csv_in)
print(f"[OVERRIDE] {csv_in} 已被更新为含 precision 的版本。")
