import os, glob, re, datetime as dt
import matplotlib.pyplot as plt
import pandas as pd

ROOT = "/home/yaohui/OpenPCDet"
OUT = os.path.join(ROOT, "reports", f"compare_{dt.datetime.now():%Y%m%d-%H%M}")
os.makedirs(OUT, exist_ok=True)

def latest(pat):
    fs = glob.glob(pat)
    if not fs: return None
    fs.sort(key=lambda p: os.path.getmtime(p))
    return fs[-1]

def parse_eval_log(logpath):
    txt = open(logpath, "r", encoding="utf-8", errors="ignore").read()

    def f1(p, d=None):
        m = re.search(p, txt)
        return float(m.group(1)) if m else d
    def ints(p):
        m = re.search(p, txt)
        return tuple(map(int, m.groups())) if m else None

    # latency
    sec = f1(r"sec_per_example:\s*([0-9.]+)\s*second")
    # recall@0.3（最终）
    rec03 = f1(r"recall_rcnn_0\.3:\s*([0-9.]+)")
    # tqdm 里的 TP/GT（形如 recall_0.3=(589, 589) / 1400）
    prg = ints(r"recall_0\.3=\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*/\s*(\d+)")
    tp = prg[1] if prg else None
    gt = prg[2] if prg else None
    # 总检测数
    total_det = None
    m = re.search(r"Total detections:\s*([0-9]+)", txt)
    if m: total_det = int(m.group(1))
    # 兜底：Frames × 平均每帧检测数
    if total_det is None:
        mF = re.search(r"Frames:\s*([0-9]+)", txt)
        mA = re.search(r"Average predicted number of objects\(\d+ samples\):\s*([0-9.]+)", txt)
        if mF and mA:
            total_det = int(round(float(mF.group(1)) * float(mA.group(1))))
    prec03 = (tp / total_det) if (tp is not None and total_det) else None

    return {
        "latency": sec,            # s / frame
        "recall_03": rec03,        # 0~1
        "tp_03": tp,
        "gt": gt,
        "total_det": total_det,
        "precision_03": prec03     # 0~1
    }

# 找两份日志（你刚跑出来的对比）
prcnn_log = latest(f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_prcnn_s0.05_n0.7/eval/*/val/default/log_eval_*.txt")
pp_log    = latest(f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_pillars_s0.05_n0.7/eval/*/val/default/log_eval_*.txt")
if not prcnn_log or not pp_log:
    raise SystemExit("[ERR] 没找到对比日志，请先完成两边的 cmp_* 评测。")

prcnn = parse_eval_log(prcnn_log)
pp    = parse_eval_log(pp_log)

# === 图1：Accuracy(≈Precision@IoU=0.3) – Latency ===
fig1 = plt.figure(figsize=(8,6))
x = [ (pp["precision_03"] or 0)*100, (prcnn["precision_03"] or 0)*100 ]
y = [ pp["latency"], prcnn["latency"] ]
labels = [ "PointPillars (60e)", "PointRCNN (PointNet++)" ]
plt.plot(x, y, marker="o")
for xi, yi, lb in zip(x, y, labels):
    plt.scatter([xi], [yi])
    plt.annotate(f"{lb}\n({xi:.2f}%, {yi:.2f}s)", (xi, yi), xytext=(5,5), textcoords="offset points")
plt.xlabel("Accuracy ≈ Precision@IoU=0.3 (%)")
plt.ylabel("Latency (s / frame)")
plt.title("Accuracy–Latency (IoU=0.3)")
plt.grid(True, alpha=0.3)
p1 = os.path.join(OUT, "fig1_accuracy_latency.png")
plt.tight_layout(); plt.savefig(p1, dpi=160)

# === 图2：Recall@0.3 – Latency（另一个维度的对比） ===
fig2 = plt.figure(figsize=(8,6))
x2 = [ (pp["recall_03"] or 0)*100, (prcnn["recall_03"] or 0)*100 ]
y2 = y
plt.plot(x2, y2, marker="o")
for xi, yi, lb in zip(x2, y2, labels):
    plt.scatter([xi], [yi])
    plt.annotate(f"{lb}\n(R={xi:.2f}%, {yi:.2f}s)", (xi, yi), xytext=(5,5), textcoords="offset points")
plt.xlabel("Recall @ IoU=0.3 (%)")
plt.ylabel("Latency (s / frame)")
plt.title("Recall–Latency (IoU=0.3)")
plt.grid(True, alpha=0.3)
p2 = os.path.join(OUT, "fig2_recall_latency.png")
plt.tight_layout(); plt.savefig(p2, dpi=160)

# === 图3（可选）：PRCNN 阈值敏感性曲线：不同 score 阈值下 Recall@0.3 ===
csv = latest(f"{ROOT}/logs/sweep_summary.csv")
if csv and os.path.exists(csv):
    try:
        df = pd.read_csv(csv)
        df = df[df["tag"].astype(str).str.contains("grid_s")]
        if len(df) > 0:
            # 解析 score / nms
            df["score"] = df["tag"].str.extract(r"s([0-9.]+)").astype(float)
            df["nms"]   = df["tag"].str.extract(r"n([0-9.]+)").astype(float)
            df = df.sort_values(["nms","score"])
            fig3 = plt.figure(figsize=(8,6))
            for nms, sub in df.groupby("nms"):
                plt.plot(sub["score"], sub["recall_rcnn_0.3"]*100, marker="o", label=f"NMS={nms}")
            # Pillars 的对比线（使用你当前阈值）
            if pp["recall_03"] is not None:
                plt.axhline(pp["recall_03"]*100, linestyle="--", linewidth=1, label=f"Pillars @0.05: R={pp['recall_03']*100:.2f}%")
            plt.xlabel("Score threshold")
            plt.ylabel("Recall @ IoU=0.3 (%)")
            plt.title("PointRCNN: Recall vs Score (sweep)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            p3 = os.path.join(OUT, "fig3_prcnn_recall_vs_score.png")
            plt.tight_layout(); plt.savefig(p3, dpi=160)
    except Exception as e:
        print("[WARN] 画阈值曲线失败：", e)

# 简要结论 md
md = []
def pct(x): return "N/A" if x is None else f"{x*100:.2f}%"
md += ["# Compare: PointPillars vs PointRCNN",
       "",
       f"- 输出目录：`{OUT}`",
       "## 指标（IoU=0.3，score=0.05, NMS=0.7）",
       f"- PointPillars: latency={pp['latency']:.4f}s, recall={pct(pp['recall_03'])}, accuracy≈precision={pct(pp['precision_03'])}, TP={pp['tp_03']}, GT={pp['gt']}, det_total={pp['total_det']}",
       f"- PointRCNN  : latency={prcnn['latency']:.4f}s, recall={pct(prcnn['recall_03'])}, accuracy≈precision={pct(prcnn['precision_03'])}, TP={prcnn['tp_03']}, GT={prcnn['gt']}, det_total={prcnn['total_det']}",
       "",
       "> 说明：这里把“准确度”用 Precision@IoU=0.3 近似（TP/预测总数）。你当前两边都保留每帧最多 300 个候选（det_total≈帧数×300），因此 Precision 会较低；如果后处理阈值提高、或按每类/每帧做更严格过滤，Precision 会显著上升。"]
open(os.path.join(OUT, "compare_summary.md"), "w").write("\n".join(md))

print("== DONE ==")
print("图1  精度-延迟：", p1)
print("图2  召回-延迟：", p2)
if os.path.exists(os.path.join(OUT, "fig3_prcnn_recall_vs_score.png")):
    print("图3  PRCNN 阈值-召回：", os.path.join(OUT, "fig3_prcnn_recall_vs_score.png"))
print("摘要：", os.path.join(OUT, "compare_summary.md"))
