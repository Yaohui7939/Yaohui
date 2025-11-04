import os, glob, csv, math, collections
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"

def latest_csv():
    cand = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*/compare_points.csv"),
                  key=lambda p: os.path.getmtime(p))
    if not cand:
        raise SystemExit("[ERR] 找不到 reports/tradeoff_*/compare_points.csv，请先跑 plot_tradeoffs_from_runs.py")
    return cand[-1]

def read_points(csv_path):
    rows=[]
    with open(csv_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            # 尽量鲁棒地取字段名
            model = r.get("Model") or r.get("model")
            score = float(r.get("Score","0") or 0)
            nms   = float(r.get("NMS","0.7") or 0.7)
            iou   = float(r.get("IoU","0.3") or 0.3)
            sec   = float(r.get("Latency(s)","0") or r.get("sec","0") or 0)
            fps   = float(r.get("FPS","0") or 0)
            recall= float(r.get("Recall(%)","0") or r.get("recall","0") or 0)
            #  precision、fppi 可能不存在，均做容错
            prec  = r.get("Precision(%)") or r.get("precision","")
            fppi  = r.get("FPPI") or r.get("fppi","")
            prec  = float(prec) if str(prec).strip()!='' else None
            fppi  = float(fppi) if str(fppi).strip()!='' else None
            rows.append(dict(model=model,score=score,nms=nms,iou=iou,sec=sec,fps=fps,
                             recall=recall,prec=prec,fppi=fppi))
    return rows

def ensure_out():
    out = os.path.join(ROOT,"reports","final_curves")
    os.makedirs(out, exist_ok=True)
    return out

def sort_key_for_model(m):
    return 0 if "Pillar" in m else 1

def plot_recall_latency(rows, outdir):
    # 选 IoU=0.3 做主对比
    pts = [r for r in rows if abs(r["iou"]-0.3)<1e-6 and r["sec"]>0]
    if not pts:
        print("[WARN] recall-latency: 没有 IoU=0.3 数据")
        return
    plt.figure(figsize=(10,6))
    for model, grp in sorted(collections.defaultdict(list,{r["model"]:[] for r in pts}).items(),
                             key=lambda kv: sort_key_for_model(kv[0])):
        pass
    # 分组并按 score 排序，画折线+标注
    models = sorted(set(r["model"] for r in pts), key=sort_key_for_model)
    for m in models:
        g = sorted([r for r in pts if r["model"]==m], key=lambda x: x["score"])
        if not g: continue
        x = [r["recall"] for r in g]
        y = [r["sec"]    for r in g]
        lbl = f"{m} (IoU=0.3)"
        plt.plot(x,y,marker='o',label=lbl)
        for r in g:
            plt.annotate(f"s={r['score']:.2f}", (r["recall"], r["sec"]), fontsize=9,
                         xytext=(5,3), textcoords="offset points")
    plt.xlabel("Recall @ IoU=0.3 (%)")
    plt.ylabel("Latency (s / frame)")
    plt.title("Recall–Latency (trade-off by score)")
    plt.grid(True, ls='--', alpha=0.4)
    plt.legend()
    p=os.path.join(outdir,"final_recall_latency.png")
    plt.tight_layout(); plt.savefig(p, dpi=180); plt.close()
    print("FIG:",p)

def plot_recall_fppi(rows, outdir):
    pts = [r for r in rows if abs(r["iou"]-0.3)<1e-6 and r.get("fppi") is not None and r["fppi"]>0]
    if not pts:
        print("[WARN] recall-fppi: 没有 fppi 数据（需要 compare_points.csv 里有 FPPI 列）")
        return
    plt.figure(figsize=(10,6))
    models = sorted(set(r["model"] for r in pts), key=sort_key_for_model)
    for m in models:
        g = sorted([r for r in pts if r["model"]==m], key=lambda x: x["score"])
        x=[r["fppi"] for r in g]; y=[r["recall"] for r in g]
        plt.plot(x,y,marker='o',label=m)
        for r in g:
            plt.annotate(f"s={r['score']:.2f}", (r["fppi"], r["recall"]),
                         fontsize=9, xytext=(5,3), textcoords="offset points")
    plt.xscale("log")
    plt.xlabel("FPPI (false positives / image) [log]")
    plt.ylabel("Recall @ IoU=0.3 (%)")
    plt.title("Recall–FPPI")
    plt.grid(True, ls='--', alpha=0.4)
    plt.legend()
    p=os.path.join(outdir,"final_recall_fppi.png")
    plt.tight_layout(); plt.savefig(p, dpi=180); plt.close()
    print("FIG:",p)

def plot_iou_sweep_best(rows, outdir):
    # 对每个 IoU：取该模型“所有 score 阈值中的最大 recall”，并用误差棒表示 [min,max] 区间
    models = sorted(set(r["model"] for r in rows), key=sort_key_for_model)
    ious   = sorted(set(round(r["iou"],2) for r in rows))
    if not ious:
        print("[WARN] IoU sweep: 没有 IoU 数据")
        return
    plt.figure(figsize=(10,6))
    for m in models:
        best=[]; lo=[]; hi=[]; xs=[]
        for iou in ious:
            g = [r["recall"] for r in rows if r["model"]==m and abs(r["iou"]-iou)<1e-6]
            if not g: continue
            xs.append(iou); b=max(g); best.append(b); lo.append(b-min(g)); hi.append(max(g)-b)
        if not xs: continue
        yerr=[lo,hi]
        plt.errorbar(xs,best, yerr=yerr, marker='o', capsize=4, label=m)
    plt.xticks(ious, [f"{x:.1f}" for x in ious])
    plt.xlabel("IoU threshold")
    plt.ylabel("Best Recall across scores (%)")
    plt.title("IoU sweep — best recall w/ score-range (error bars = min/max over scores)")
    plt.grid(True, ls='--', alpha=0.4)
    plt.legend()
    p=os.path.join(outdir,"final_iou_sweep_best.png")
    plt.tight_layout(); plt.savefig(p, dpi=180); plt.close()
    print("FIG:",p)

if __name__=="__main__":
    csv_path = latest_csv()
    print("CSV:", csv_path)
    rows = read_points(csv_path)
    out  = ensure_out()
    plot_recall_latency(rows, out)
    plot_recall_fppi(rows, out)
    plot_iou_sweep_best(rows, out)
    print("输出目录：", out)
