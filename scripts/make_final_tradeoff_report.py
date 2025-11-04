import os, glob, re, csv, math, datetime as dt
import matplotlib.pyplot as plt
from collections import defaultdict, namedtuple

ROOT = "/home/yaohui/OpenPCDet"
NOW = dt.datetime.now().strftime("%Y%m%d-%H%M")
OUT = os.path.join(ROOT, "reports", f"final_tradeoff_{NOW}")
os.makedirs(OUT, exist_ok=True)

LogRec = namedtuple("LogRec", "model score nms frames total_det sec_per_example "
                              "recall03 recall05 recall07 tp03 gt03 path tag")

def latest(glob_pat):
    fs = glob.glob(glob_pat, recursive=True)
    if not fs: return None
    fs.sort(key=lambda p: os.path.getmtime(p))
    return fs[-1]

def parse_log(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()

    def gfloat(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    def gint(pat):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else None

    # sec_per_example
    sec = gfloat(r"sec_per_example:\s*([0-9.]+)\s*second")
    # Frames / Total detections（两种格式都尝试）
    frames = gint(r"Frames:\s*([0-9]+)")
    total_det = gint(r"Total detections:\s*([0-9]+)")
    if total_det is None:
        avg_pred = gfloat(r"Average predicted number of objects\((\d+)\s+samples\):\s*([0-9.]+)")
        # 上面正则有两组，第一组其实是 frames；再解析一遍更稳妥
        m = re.search(r"Average predicted number of objects\((\d+)\s+samples\):\s*([0-9.]+)", txt)
        if m:
            frames = frames or int(m.group(1))
            total_det = int(round(float(m.group(2))*frames))

    # Recall at IoU
    r03 = gfloat(r"recall_rcnn_0\.3:\s*([0-9.]+)")
    r05 = gfloat(r"recall_rcnn_0\.5:\s*([0-9.]+)")
    r07 = gfloat(r"recall_rcnn_0\.7:\s*([0-9.]+)")

    # 解析进度条里的 “(tp,tp) / gt”
    tp03 = None; gt03 = None
    m = re.search(r"recall_0\.3=\(\s*(\d+)\s*,\s*\1\s*\)\s*/\s*(\d+)", txt)
    if m:
        tp03, gt03 = int(m.group(1)), int(m.group(2))

    # 兜底：如果没有进度条但有 recall 与 gt（极少见）
    if tp03 is None and (r03 is not None):
        m2 = re.search(r"/\s*(\d+)\s*\)?\s*$", txt, flags=re.M)
        if m2:
            gt03 = int(m2.group(1))
            tp03 = int(round((r03 or 0)*gt03))

    return dict(sec=sec, frames=frames, total_det=total_det,
                r03=r03, r05=r05, r07=r07, tp03=tp03, gt03=gt03)

def collect():
    patterns = [
        ( "PointPillars", f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_*/eval/*/val/default/log_eval_*.txt" ),
        ( "PointRCNN",    f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_*/eval/*/val/default/log_eval_*.txt" ),
    ]
    recs = []
    for model, pat in patterns:
        for p in glob.glob(pat):
            tag = os.path.basename(os.path.dirname(os.path.dirname(p)))  # .../eval/epoch_X/val/default
            # 从 cmp_ 标签中读 score 阈值
            # 例如 cmp_pillars_s0.05_n0.7 或 cmp_prcnn_s0.3_n0.7
            m = re.search(r"_s(\d+(?:\.\d+)?)_n(\d+(?:\.\d+)?)", tag) or re.search(r"_s(\d+(?:\.\d+)?)", p)
            score = float(m.group(1)) if m else None
            nmsm = re.search(r"_n(\d+(?:\.\d+)?)", tag)
            nms = float(nmsm.group(1)) if nmsm else None

            d = parse_log(p)
            if d["frames"] is None or d["sec"] is None or d["r03"] is None:
                # 必要字段缺失就跳过
                continue

            recs.append(LogRec(
                model=model,
                score=score,
                nms=nms,
                frames=d["frames"],
                total_det=d["total_det"],
                sec_per_example=d["sec"],
                recall03=(d["r03"]*100.0 if d["r03"] is not None else None),
                recall05=(d["r05"]*100.0 if d["r05"] is not None else None),
                recall07=(d["r07"]*100.0 if d["r07"] is not None else None),
                tp03=d["tp03"],
                gt03=d["gt03"],
                path=p,
                tag=tag
            ))
    return recs

def fppi_of(rec: LogRec):
    if rec.total_det is None or rec.tp03 is None or rec.frames in (None, 0):
        return None
    fp = rec.total_det - rec.tp03
    return fp / rec.frames

def fps(sec):
    return (1.0/sec) if (sec and sec>0) else None

def pareto_front(points):
    # points: list of (x=recall, y=latency, payload)
    # keep points that are not dominated (another has >= recall and <= latency, one strict)
    pts = sorted(points, key=lambda t: (-t[0], t[1]))  # high recall first, then low latency
    front = []
    best_y = float('inf')
    for r,l,p in pts:
        if l < best_y:
            front.append((r,l,p))
            best_y = l
    # restore ascending recall for plotting
    return sorted(front, key=lambda t: t[0])

def main():
    recs = collect()
    if not recs:
        print("[ERR] 没找到日志（请先跑过 cmp_* 评测）")
        return

    # 写 CSV
    csv_path = os.path.join(OUT, "compare_points.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","score","nms","frames","sec_per_example","FPS","recall@0.3%","recall@0.5%","recall@0.7%","TP@0.3","GT@0.3","total_det","FPPI","log_path"])
        for r in recs:
            w.writerow([r.model, r.score, r.nms, r.frames, r.sec_per_example,
                        fps(r.sec_per_example),
                        r.recall03, r.recall05, r.recall07, r.tp03, r.gt03, r.total_det,
                        fppi_of(r), r.path])

    # 1) Recall–Latency（主图）
    plt.figure(figsize=(12,7))
    colors = {"PointPillars":"C0","PointRCNN":"C1"}
    grouped = defaultdict(list)
    for r in recs:
        if r.recall03 is None: continue
        grouped[r.model].append(r)
    for model, arr in grouped.items():
        arr = sorted(arr, key=lambda x: (x.recall03, x.sec_per_example))
        xs = [a.recall03 for a in arr]
        ys = [a.sec_per_example for a in arr]
        plt.plot(xs, ys, "-o", label=model, alpha=0.8)
        # Pareto 前沿
        pf = pareto_front([(a.recall03, a.sec_per_example, a) for a in arr])
        if len(pf) >= 2:
            plt.plot([r for r,l,_ in pf], [l for r,l,_ in pf], "--", color=colors.get(model,"k"), alpha=0.5)
        # 推荐点：在本模型 recall >= 0.95*max_recall 下 FPPI 最小（若无 FPPI，用最小 sec）
        max_rec = max([a.recall03 for a in arr if a.recall03 is not None])
        cand = [a for a in arr if a.recall03 is not None and a.recall03 >= 0.95*max_rec]
        cand.sort(key=lambda a: (fppi_of(a) if fppi_of(a) is not None else float('inf'), a.sec_per_example))
        if cand:
            best = cand[0]
            plt.scatter([best.recall03],[best.sec_per_example], s=180, marker="*", color=colors.get(model,"k"), edgecolors="k", zorder=5)
            plt.text(best.recall03, best.sec_per_example, f"  ★{model}@s={best.score}", va="bottom", fontsize=10)

    plt.xlabel("Recall @ IoU=0.3 (%)")
    plt.ylabel("Latency (s / frame)")
    plt.title("Recall–Latency (主图)")
    plt.grid(True, ls="--", alpha=0.3)
    plt.legend()
    fig1 = os.path.join(OUT, "recall_latency.png")
    plt.tight_layout(); plt.savefig(fig1, dpi=200)

    # 2) Recall–FPPI（DET 风格）
    plt.figure(figsize=(12,7))
    for model, arr in grouped.items():
        arr = sorted(arr, key=lambda x: (x.recall03, x.sec_per_example))
        xs=[]; ys=[]
        for a in arr:
            val = fppi_of(a)
            if val is None or val<=0: continue
            xs.append(val); ys.append(a.recall03)
        if xs:
            plt.plot(xs, ys, "-o", label=model, alpha=0.85)
    plt.xscale("log")
    plt.xlabel("FPPI (false positives per image)  [log]")
    plt.ylabel("Recall @ IoU=0.3 (%)")
    plt.title("Recall–FPPI")
    plt.grid(True, ls="--", alpha=0.3, which="both")
    plt.legend()
    fig2 = os.path.join(OUT, "recall_fppi.png")
    plt.tight_layout(); plt.savefig(fig2, dpi=200)

    # 3) Score 扫描：Recall/FPPI vs Score（双子图）
    plt.figure(figsize=(12,8))
    ax1 = plt.subplot(2,1,1)
    for model, arr in grouped.items():
        arr = sorted([a for a in arr if a.score is not None], key=lambda x: x.score)
        if not arr: continue
        ax1.plot([a.score for a in arr], [a.recall03 for a in arr], "-o", label=model)
    ax1.set_xlabel("Score threshold"); ax1.set_ylabel("Recall @ IoU=0.3 (%)"); ax1.set_title("Recall vs Score"); ax1.grid(True, ls="--", alpha=0.3); ax1.legend()

    ax2 = plt.subplot(2,1,2)
    for model, arr in grouped.items():
        arr = sorted([a for a in arr if a.score is not None and fppi_of(a) is not None and fppi_of(a)>0], key=lambda x: x.score)
        if not arr: continue
        ax2.plot([a.score for a in arr], [fppi_of(a) for a in arr], "-o", label=model)
    ax2.set_yscale("log")
    ax2.set_xlabel("Score threshold"); ax2.set_ylabel("FPPI  [log]"); ax2.set_title("FPPI vs Score"); ax2.grid(True, ls="--", alpha=0.3, which="both"); ax2.legend()

    fig3 = os.path.join(OUT, "score_sweep_recall_fppi.png")
    plt.tight_layout(); plt.savefig(fig3, dpi=200)

    # README（给报告用的简述）
    rec_txt = []
    rec_txt.append("# Final Trade-off Report\n")
    rec_txt.append(f"- Generated at: {NOW}\n")
    rec_txt.append(f"- Source logs: cmp_* under output/training/... for PointPillars & PointRCNN\n")
    rec_txt.append("\n## Recommended operating points (per model)\n")
    for model, arr in grouped.items():
        arr2 = [a for a in arr if a.recall03 is not None]
        if not arr2: continue
        max_rec = max(a.recall03 for a in arr2)
        cand = [a for a in arr2 if a.recall03 >= 0.95*max_rec]
        cand.sort(key=lambda a: (fppi_of(a) if fppi_of(a) is not None else float('inf'), a.sec_per_example))
        best = cand[0] if cand else sorted(arr2, key=lambda a:a.sec_per_example)[0]
        rec_txt.append(f"- **{model}** @ s={best.score} : Recall@0.3={best.recall03:.2f}%, Latency={best.sec_per_example:.2f}s, "
                       f"FPS={fps(best.sec_per_example):.3f}/s, FPPI={(fppi_of(best) if fppi_of(best) is not None else float('nan')):.2f}")
    rec_txt.append("\n## Files\n")
    rec_txt.append(f"- CSV: `{os.path.relpath(csv_path, ROOT)}`")
    rec_txt.append(f"- FIG: `{os.path.relpath(fig1, ROOT)}` (主图)")
    rec_txt.append(f"- FIG: `{os.path.relpath(fig2, ROOT)}`")
    rec_txt.append(f"- FIG: `{os.path.relpath(fig3, ROOT)}`\n")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rec_txt))

    print("== 导出 ==")
    print("CSV :", csv_path)
    print("FIG :", fig1)
    print("FIG :", fig2)
    print("FIG :", fig3)
    print("输出目录：", OUT)

if __name__ == "__main__":
    main()
