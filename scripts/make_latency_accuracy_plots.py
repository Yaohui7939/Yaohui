import os, glob, re, math, datetime as dt
import matplotlib.pyplot as plt

ROOT = "/home/yaohui/OpenPCDet"

def latest(glob_pat):
    fs = glob.glob(glob_pat)
    if not fs: return None
    fs.sort(key=lambda p: os.path.getmtime(p))
    return fs[-1]

def parse_log(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()

    def grab_float(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    def grab_int(pat):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else None

    # 基础字段
    sec_per_example = grab_float(r"sec_per_example:\s*([0-9.]+)\s*second")
    frames = grab_int(r"Frames:\s*(\d+)")
    total_det = grab_int(r"Total detections:\s*(\d+)")
    det_per_frame = grab_float(r"Average predicted number of objects\([^)]*\):\s*([0-9.]+)")
    r03 = grab_float(r"recall_rcnn_0\.3:\s*([0-9.]+)")
    r05 = grab_float(r"recall_rcnn_0\.5:\s*([0-9.]+)")
    r07 = grab_float(r"recall_rcnn_0\.7:\s*([0-9.]+)")

    # 进度条行里抓 TP/GT（用最后一次出现）
    ms = re.findall(r"recall_0\.3=\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*/\s*(\d+)", txt)
    roi_tp_03 = rcnn_tp_03 = gt_03 = None
    if ms:
        roi_tp_03 = int(ms[-1][0])
        rcnn_tp_03 = int(ms[-1][1])
        gt_03 = int(ms[-1][2])

    # 兜底：total_det
    if total_det is None and frames is not None and det_per_frame is not None:
        total_det = int(round(frames * det_per_frame))

    # 兜底：rcnn_tp_03
    if rcnn_tp_03 is None and (r03 is not None) and (gt_03 is not None):
        rcnn_tp_03 = int(round(r03 * gt_03))

    # 计算 Precision@0.3
    precision_03 = None
    if (rcnn_tp_03 is not None) and (total_det not in (None, 0)):
        precision_03 = rcnn_tp_03 / total_det

    return {
        "path": path,
        "latency": sec_per_example if sec_per_example is not None else float('nan'),
        "fps": (1.0/sec_per_example) if sec_per_example not in (None, 0) else float('nan'),
        "frames": frames if frames is not None else 0,
        "total_det": total_det if total_det is not None else 0,
        "det_per_frame": det_per_frame if det_per_frame is not None else float('nan'),
        "recall_0_3": r03 if r03 is not None else float('nan'),
        "recall_0_5": r05 if r05 is not None else float('nan'),
        "recall_0_7": r07 if r07 is not None else float('nan'),
        "rcnn_tp_03": rcnn_tp_03,
        "gt_03": gt_03,
        "precision_03": precision_03
    }

# 日志路径（按你实际已生成的 cmp_* 目录）
PR_GLOB = f"{ROOT}/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_prcnn_s0.05_n0.7/eval/*/val/default/log_eval*.txt"
PP_GLOB = f"{ROOT}/output/training/cfgs/carla_custom_pointpillars/cmp_pillars_s0.05_n0.7/eval/*/val/default/log_eval*.txt"

pr_log = latest(PR_GLOB)
pp_log = latest(PP_GLOB)
if not pr_log or not pp_log:
    raise SystemExit(f"[ERR] 找不到日志：PR={pr_log}  PP={pp_log}")

pr = parse_log(pr_log)
pp = parse_log(pp_log)

rows = [
    ("PointRCNN (PointNet++)", pr),
    ("PointPillars (60e)", pp),
]

# 输出目录
date = dt.date.today().isoformat()
out_dir = os.path.join(ROOT, f"reports/{date}_final")
os.makedirs(out_dir, exist_ok=True)

def fmt(x, kind="f", k=3):
    if x is None: return ""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return ""
    if kind == "i":
        return str(int(x))
    return f"{x:.{k}f}"

# 保存 CSV
csv_path = os.path.join(out_dir, "latency_compare.csv")
with open(csv_path, "w", encoding="utf-8") as f:
    f.write("模型,延迟(s/帧),FPS,Frames,总预测,每帧预测,Recall@0.3,Recall@0.5,Recall@0.7,TP@0.3,GT@0.3,Precision@0.3,日志\n")
    for name, d in rows:
        f.write(",".join([
            name,
            fmt(d["latency"], "f", 6),
            fmt(d["fps"], "f", 2),
            fmt(d["frames"], "i"),
            fmt(d["total_det"], "i"),
            fmt(d["det_per_frame"], "f", 3),
            fmt(d["recall_0_3"], "f", 6),
            fmt(d["recall_0_5"], "f", 6),
            fmt(d["recall_0_7"], "f", 6),
            fmt(d["rcnn_tp_03"], "i"),
            fmt(d["gt_03"], "i"),
            fmt(d["precision_03"], "f", 6),
            d["path"]
        ]) + "\n")

# Precision@0.3 vs Latency
plt.figure()
xs = [d["latency"] for _, d in rows]
ys = [(d["precision_03"]*100) if (d["precision_03"] is not None) else float('nan') for _, d in rows]
labels = [name for name, _ in rows]
plt.plot(xs, ys, marker='o')
for x, y, lb in zip(xs, ys, labels):
    if not (isinstance(y, float) and math.isnan(y)):
        plt.annotate(f"{lb}\n({x:.2f}s, {y:.2f}%)", (x, y))
plt.xlabel("Latency (s / frame)")
plt.ylabel("Precision @ IoU=0.3 (%)")
plt.title("Precision–Latency (IoU=0.3)")
plt.grid(True, linestyle='--', alpha=0.3)
pl_path = os.path.join(out_dir, "precision_latency_iou0.3.png")
plt.tight_layout(); plt.savefig(pl_path, dpi=150)

# Recall@0.3 vs Latency
plt.figure()
ys_r = [(d["recall_0_3"]*100) if not (isinstance(d["recall_0_3"], float) and math.isnan(d["recall_0_3"])) else float('nan') for _, d in rows]
plt.plot(xs, ys_r, marker='o')
for x, y, lb in zip(xs, ys_r, labels):
    if not (isinstance(y, float) and math.isnan(y)):
        plt.annotate(f"{lb}\n({x:.2f}s, {y:.2f}%)", (x, y))
plt.xlabel("Latency (s / frame)")
plt.ylabel("Recall @ IoU=0.3 (%)")
plt.title("Recall–Latency (IoU=0.3)")
plt.grid(True, linestyle='--', alpha=0.3)
rl_path = os.path.join(out_dir, "recall_latency_iou0.3.png")
plt.tight_layout(); plt.savefig(rl_path, dpi=150)

# README
md_path = os.path.join(out_dir, "plots.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Latency vs Accuracy Plots\n\n")
    f.write(f"- Precision–Latency: `precision_latency_iou0.3.png`\n")
    f.write(f"- Recall–Latency: `recall_latency_iou0.3.png`\n")
    f.write(f"- 数据表: `latency_compare.csv`\n\n")
    for name, d in rows:
        p_str = f"{d['precision_03']*100:.2f}%" if d['precision_03'] is not None else "N/A"
        r_str = f"{d['recall_0_3']*100:.2f}%" if not (isinstance(d['recall_0_3'], float) and math.isnan(d['recall_0_3'])) else "N/A"
        f.write(f"- {name}: latency={fmt(d['latency'],'f',3)}s, FPS={fmt(d['fps'],'f',2)}, "
                f"R@0.3={r_str}, P@0.3={p_str} "
                f"(TP={fmt(d['rcnn_tp_03'],'i')}, GT={fmt(d['gt_03'],'i')}), dets/frame={fmt(d['det_per_frame'],'f',1)}\n")

print("== 输出完成 ==")
print("CSV :", csv_path)
print("图1 :", pl_path)
print("图2 :", rl_path)
print("日志 PR:", pr_log)
print("日志 PP:", pp_log)
