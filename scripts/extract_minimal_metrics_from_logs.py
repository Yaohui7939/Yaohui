import os, re, glob, json, csv, sys, datetime as dt
from pathlib import Path

def latest(path_glob):
    files = sorted(glob.glob(path_glob))
    return files[-1] if files else None

def parse_one_log(log_path):
    txt = Path(log_path).read_text(encoding="utf-8", errors="ignore")

    # recall_0.3=(a, b) / c  -> a=ROI TP, b=RCNN TP, c=GT
    m = re.search(r"recall_0\.3=\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*/\s*(\d+)", txt)
    roi_tp, rcnn_tp, gt = (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (None, None, None)

    # Frames & total detections
    m = re.search(r"Frames:\s*(\d+),\s*Total detections:\s*(\d+)", txt)
    if m:
        frames, pred_total = int(m.group(1)), int(m.group(2))
    else:
        m2 = re.search(r"Average predicted number of objects\((\d+)\s+samples\):\s*([0-9.]+)", txt)
        if m2:
            frames = int(m2.group(1))
            avg = float(m2.group(2))
            pred_total = int(round(frames * avg))
        else:
            frames = pred_total = None

    # latency
    m = re.search(r"sec_per_example:\s*([0-9.]+)\s*second", txt)
    sec_per_example = float(m.group(1)) if m else None

    # model name
    m = re.search(r"cfg\.MODEL\.NAME:\s*([A-Za-z0-9_]+)", txt)
    model = m.group(1) if m else None

    # score 阈值
    m = re.search(r"MODEL\.(?:POST_PROCESSING|ROI_HEAD).*SCORE_THRESH',?\s*'([0-9.]+)'", txt)
    score = float(m.group(1)) if m else None

    # nms 阈值
    m = re.search(r"NMS[_A-Z.]*THRESH',?\s*'([0-9.]+)'", txt)
    nms = float(m.group(1)) if m else None

    # derive
    tp_03 = rcnn_tp
    gt_03 = gt
    precision_03 = (tp_03 / pred_total) if (tp_03 is not None and pred_total) else None
    recall_03    = (tp_03 / gt_03)      if (tp_03 is not None and gt_03)      else None
    fppi         = ((pred_total - (tp_03 or 0)) / frames) if (pred_total and frames) else None

    return {
        "model": model, "score": score, "nms": nms,
        "frames": frames, "gt_03": gt_03, "tp_03": tp_03, "pred_total": pred_total,
        "sec_per_example": sec_per_example,
        "precision_03": precision_03, "recall_03": recall_03, "fppi": fppi,
        "log_path": str(log_path), "timestamp": dt.datetime.now().isoformat(timespec="seconds")
    }

def write_pair(result_dir):
    result_dir = Path(result_dir)
    logs = sorted(result_dir.glob("log_eval_*.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return False
    d = parse_one_log(str(logs[-1]))
    # JSON
    (result_dir / "minimal_metrics.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    # CSV
    keys = ["model","score","nms","frames","gt_03","tp_03","pred_total","sec_per_example","precision_03","recall_03","fppi","log_path","timestamp"]
    with open(result_dir / "minimal_metrics.csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerow(d)
    print(f"[OK] {result_dir} -> minimal_metrics.(csv/json)")
    return True

def main():
    args = sys.argv[1:]
    targets = []
    if args:
        for a in args:
            targets += glob.glob(a)
    else:
        # 扫描所有 cmp_* 的 eval 结果目录
        roots = [
            "output/training/cfgs/carla_custom_pointpillars",
            "output/training/cfgs/carla_custom_pointrcnn_smoke",
            "output/**/carla_custom_pointpillars",
            "output/**/carla_custom_pointrcnn_smoke",
        ]
        for r in roots:
            for base in glob.glob(r):
                targets += glob.glob(os.path.join(base, "cmp_*", "eval", "*", "val", "default"))

    if not targets:
        print("[ERR] 没找到评测目录")
        sys.exit(2)

    ok = 0
    for t in targets:
        try:
            ok += write_pair(t)
        except Exception as e:
            print(f"[SKIP] {t}: {e}")
    print(f"== 完成，写出 {ok} 个 minimal_metrics")
if __name__ == "__main__":
    main()
