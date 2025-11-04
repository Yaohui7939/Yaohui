import re, csv, glob, os, statistics

ROOT = "/home/yaohui/OpenPCDet"
LOG_DIR = os.path.join(ROOT, "logs")
OUT_CSV = os.path.join(LOG_DIR, "sweep_summary.csv")

# 兼容多种常见日志格式的正则
patterns = {
    "recall_roi_0.3": re.compile(r"recall_roi_0\.3:\s*([0-9.]+)"),
    "recall_rcnn_0.3": re.compile(r"recall_rcnn_0\.3:\s*([0-9.]+)"),
    "recall_roi_0.5": re.compile(r"recall_roi_0\.5:\s*([0-9.]+)"),
    "recall_rcnn_0.5": re.compile(r"recall_rcnn_0\.5:\s*([0-9.]+)"),
    "recall_roi_0.7": re.compile(r"recall_roi_0\.7:\s*([0-9.]+)"),
    "recall_rcnn_0.7": re.compile(r"recall_rcnn_0\.7:\s*([0-9.]+)"),
    "avg_pred": re.compile(r"Average predicted number of objects\(.*?\):\s*([0-9.]+)"),
    "frames": re.compile(r"Frames:\s*(\d+)"),
    "total_det": re.compile(r"Total detections:\s*(\d+)"),
    "car": re.compile(r"(?:Class\s+Car|Car):\s*(\d+)"),
    "ped": re.compile(r"(?:Class\s+Pedestrian|Pedestrian):\s*(\d+)"),

    # 常见 AP 输出（不同版本/数据集格式差异较大，尽量宽松）
    # 例如：Car AP@0.50: 0.712 / AP@0.50,0.25,0.25: 0.71, 0.68, 0.65 / mAP@0.5: 0.48 等
    "car_ap50": re.compile(r"(?:Car|car)[^\n]*AP@0\.50[^:]*:\s*([0-9.]+)"),
    "ped_ap50": re.compile(r"(?:Pedestrian|ped)[^\n]*AP@0\.50[^:]*:\s*([0-9.]+)"),
    "map50": re.compile(r"(?:mAP|map)\s*@\s*0\.50[^:]*:\s*([0-9.]+)", re.IGNORECASE),
}

def pick_one(pat, text, default=""):
    m = pat.search(text)
    return m.group(1) if m else default

rows = []
for log_path in sorted(glob.glob(os.path.join(LOG_DIR, "grid_s*_n*.log"))):
    name = os.path.basename(log_path)  # grid_s0.05_n0.50.log
    tag = os.path.splitext(name)[0]
    # 从文件名解析 S / N
    ms = re.search(r"grid_s([0-9.]+)_n([0-9.]+)", tag)
    score = ms.group(1) if ms else ""
    nms = ms.group(2) if ms else ""

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    frames = pick_one(patterns["frames"], txt, "")
    total_det = pick_one(patterns["total_det"], txt, "")
    car = pick_one(patterns["car"], txt, "")
    ped = pick_one(patterns["ped"], txt, "")

    # 计算每帧检测数
    det_per_frame = ""
    try:
        if frames and total_det:
            det_per_frame = f"{(int(total_det) / int(frames)):.3f}"
    except Exception:
        det_per_frame = ""

    # 记录异常情况（如 total_det=0 但 recall 仍>0）
    anomaly = ""
    try:
        if total_det and int(total_det) == 0:
            r = float(pick_one(patterns["recall_rcnn_0.3"], txt, "0") or 0)
            if r > 0:
                anomaly = "has_recall_but_zero_output"
    except Exception:
        pass

    data = {
        "tag": tag,
        "score_thresh": score,
        "roi_nms_thresh": nms,
        "frames": frames or "NA",
        "total_det": total_det or "NA",
        "det_per_frame": det_per_frame or "NA",
        "car": car or "NA",
        "ped": ped or "NA",
        "recall_roi_0.3": pick_one(patterns["recall_roi_0.3"], txt, "NA"),
        "recall_rcnn_0.3": pick_one(patterns["recall_rcnn_0.3"], txt, "NA"),
        "recall_roi_0.5": pick_one(patterns["recall_roi_0.5"], txt, "NA"),
        "recall_rcnn_0.5": pick_one(patterns["recall_rcnn_0.5"], txt, "NA"),
        "recall_roi_0.7": pick_one(patterns["recall_roi_0.7"], txt, "NA"),
        "recall_rcnn_0.7": pick_one(patterns["recall_rcnn_0.7"], txt, "NA"),
        "avg_pred_per_frame": pick_one(patterns["avg_pred"], txt, "NA"),
        "car_ap50": pick_one(patterns["car_ap50"], txt, "NA"),
        "ped_ap50": pick_one(patterns["ped_ap50"], txt, "NA"),
        "mAP@0.50": pick_one(patterns["map50"], txt, "NA"),
        "anomaly": anomaly,
        "log_path": log_path,
    }
    rows.append(data)

fields = [
    "tag","score_thresh","roi_nms_thresh",
    "frames","total_det","det_per_frame","car","ped",
    "recall_roi_0.3","recall_rcnn_0.3",
    "recall_roi_0.5","recall_rcnn_0.5",
    "recall_roi_0.7","recall_rcnn_0.7",
    "avg_pred_per_frame",
    "car_ap50","ped_ap50","mAP@0.50",
    "anomaly","log_path"
]

os.makedirs(LOG_DIR, exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    import csv
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"已生成汇总：{OUT_CSV}")

# 简单排名建议：
def ffloat(x, key, default=-1.0):
    try: return float(x.get(key, default))
    except: return default

if rows:
    # 1) 若有 mAP@0.50，用它排序
    rows_ap = [r for r in rows if ffloat(r, "mAP@0.50") >= 0]
    if rows_ap:
        rows_ap_sorted = sorted(rows_ap, key=lambda r: ffloat(r, "mAP@0.50"), reverse=True)
        best = rows_ap_sorted[0]
        print(f"\n[Top by mAP@0.50] {best['tag']}  mAP@0.50={best['mAP@0.50']}, det/frame={best['det_per_frame']}")
    else:
        # 2) 没有 mAP 时，用 recall_rcnn_0.5 次选 + det_per_frame 不为 0
        cand = [r for r in rows if ffloat(r, "recall_rcnn_0.5") >= 0 and r["det_per_frame"] not in ("", "NA")]
        if cand:
            # 折中排序：先 recall_rcnn_0.5，再 det_per_frame 适中（靠近中位数）
            med = statistics.median([float(c["det_per_frame"]) for c in cand])
            def score(r):
                return (ffloat(r, "recall_rcnn_0.5"), -abs(float(r["det_per_frame"]) - med))
            best = sorted(cand, key=score, reverse=True)[0]
            print(f"\n[Heuristic Top] {best['tag']}  recall_rcnn_0.5={best['recall_rcnn_0.5']}, det/frame={best['det_per_frame']} (median={med:.3f})")

    # 异常提醒
    bad = [r for r in rows if r.get("anomaly") == "has_recall_but_zero_output"]
    if bad:
        print("\n[警告] 以下组合存在有召回但最终输出为 0，通常是阈值过严导致：")
        for r in bad:
            print(f" - {r['tag']}  recall_rcnn_0.3={r['recall_rcnn_0.3']}")
