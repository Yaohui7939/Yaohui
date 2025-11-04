#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, csv, argparse, re, sys, datetime, subprocess, json

ROOT = "/home/yaohui/OpenPCDet"
CSV_PATH = os.path.join(ROOT, "logs", "sweep_summary.csv")

# ===== 按需确认（保持默认也可，与您现有流程一致） =====
CFG  = "carla_pp_prcnn_benchmark/training/cfgs/carla_custom_pointrcnn_smoke.yaml"
CKPT = "output/training/cfgs/carla_custom_pointrcnn_smoke/carla_prcnn_dbg/ckpt/checkpoint_epoch_2.pth"
INFO_TRAIN = "['infos_train_mini.pkl']"
INFO_TEST  = "['infos_val_mini.pkl']"
# =====================================================

def fnum(x):
    try:
        if x in ("", "NA", None): return None
        return float(x)
    except:
        return None

def pick_best(rows, target_det=25.0, det_min=5.0, det_max=80.0):
    # 过滤异常和过宽/过严
    clean = []
    for r in rows:
        td = r.get("total_det","")
        if td.isdigit() and int(td) == 0:   # 有召回但输出为0会在脚本里标过
            continue
        detpf = fnum(r.get("det_per_frame"))
        if detpf is None:
            continue
        if not (det_min <= detpf <= det_max):
            continue
        if r.get("anomaly","") == "has_recall_but_zero_output":
            continue
        clean.append(r)
    if not clean:
        clean = rows[:]

    with_map = [r for r in clean if fnum(r.get("mAP@0.50")) is not None]
    if with_map:
        with_map.sort(key=lambda r: fnum(r["mAP@0.50"]), reverse=True)
        return with_map[0], "by_map"

    def score_row(r):
        rc5 = fnum(r.get("recall_rcnn_0.5")) or 0.0
        rc3 = fnum(r.get("recall_rcnn_0.3")) or 0.0
        detpf = fnum(r.get("det_per_frame")) or target_det
        penalty = abs(detpf - target_det) / max(target_det, 1.0)
        return 1.0*rc5 + 0.25*rc3 - 0.15*penalty

    clean.sort(key=score_row, reverse=True)
    return clean[0], "by_heuristic"

def grep_eval_metrics(eval_dir):
    """
    尝试从 eval 目录的日志抓 AP/Recall 等关键数字（尽量鲁棒）
    返回 dict，抓不到就给空。
    """
    cand = [
        os.path.join(eval_dir, "log_test.txt"),
        os.path.join(eval_dir, "log_eval.txt"),
    ]
    txt = ""
    for p in cand:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            break
    if not txt:
        return {}

    out = {}
    # 典型 OpenPCDet 输出里常见行：Car AP@0.70, 0.50, 0.30:  x, y, z
    m = re.search(r"Car\s+AP@0\.70,\s*0\.50,\s*0\.30:\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", txt)
    if m:
        out["car_ap_0.70"] = float(m.group(1))
        out["car_ap_0.50"] = float(m.group(2))
        out["car_ap_0.30"] = float(m.group(3))
    # Recall@x.x（如有）
    m2 = re.search(r"Recall@0\.50:\s*([0-9.]+)", txt)
    if m2:
        out["recall@0.50_log"] = float(m2.group(1))
    return out

def build_cmd(tag, s, n, extra_tag):
    return [
        "python", "-u", "tools/test.py",
        "--cfg_file", CFG,
        "--ckpt", CKPT,
        "--batch_size", "1", "--workers", "0",
        "--extra_tag", extra_tag,
        "--set",
        "DATA_CONFIG.POINT_CLOUD_RANGE", "[0,-80,-3,70.4,80,1]",
        "DATA_CONFIG.INFO_PATH.train", INFO_TRAIN,
        "DATA_CONFIG.INFO_PATH.test",  INFO_TEST,
        "MODEL.POINT_HEAD.TARGET_CONFIG.BOX_CODER_CONFIG.mean_size", "[[4.516,1.888,1.777],[0.455,0.455,1.86]]",
        "MODEL.POST_PROCESSING.SCORE_THRESH", str(s),
        "MODEL.POST_PROCESSING.NMS_CONFIG.NMS_POST_MAXSIZE", "300",
        "MODEL.ROI_HEAD.NMS_CONFIG.TEST.NMS_THRESH", str(n),
        "MODEL.ROI_HEAD.NMS_CONFIG.TEST.NMS_POST_MAXSIZE", "300",
    ]

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV_PATH)
    ap.add_argument("--outdir", default=None, help="输出报告目录（默认按日期命名）")
    ap.add_argument("--run_eval", action="store_true", help="用最佳阈值再跑一次固定评测")
    ap.add_argument("--target-det", type=float, default=25.0)
    ap.add_argument("--det-min", type=float, default=5.0)
    ap.add_argument("--det-max", type=float, default=80.0)
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print("找不到 sweep_summary.csv，请先生成。")
        sys.exit(2)

    with open(args.csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("sweep_summary.csv 为空。")
        sys.exit(3)

    best, mode = pick_best(rows, args.target_det, args.det_min, args.det_max)
    tag = best["tag"]
    s = fnum(best["score_thresh"])
    n = fnum(best["roi_nms_thresh"])
    detpf = fnum(best.get("det_per_frame"))
    rc5  = fnum(best.get("recall_rcnn_0.5"))
    rc3  = fnum(best.get("recall_rcnn_0.3"))
    mp   = fnum(best.get("mAP@0.50"))

    today = datetime.date.today().strftime("%Y-%m-%d")
    outdir = args.outdir or os.path.join(ROOT, "reports", f"{today}_final")
    ensure_dir(outdir)

    # 1) 固定评测（可选）
    eval_metrics = {}
    eval_dir = ""
    if args.run_eval:
        extra_tag = f"final_{tag}"
        cmd = build_cmd(tag, s, n, extra_tag)
        print("执行固定评测：\n", " ".join(cmd), "\n")
        subprocess.run(cmd, cwd=ROOT, check=True)
        # 根据 OpenPCDet 默认输出规律，eval 目录一般如下：
        # output/training/cfgs/<...>/eval/epoch_2/val/final_<tag>/
        # 为稳妥，遍历找最近的 final_<tag> 目录
        base = os.path.join(ROOT, "output")
        most_recent = ""
        most_recent_mtime = -1
        for root, dirs, files in os.walk(base):
            for d in dirs:
                if d == extra_tag:
                    full = os.path.join(root, d)
                    mtime = os.path.getmtime(full)
                    if mtime > most_recent_mtime:
                        most_recent_mtime = mtime
                        most_recent = full
        eval_dir = most_recent
        if eval_dir:
            eval_metrics = grep_eval_metrics(eval_dir)

    # 2) 写最终表
    final_csv = os.path.join(outdir, "final_table.csv")
    headers = [
        "tag","score_thresh","nms_thresh",
        "frames","det_per_frame","total_det",
        "recall_rcnn_0.5","recall_rcnn_0.3","mAP@0.50",
        "eval_dir","car_ap_0.50","car_ap_0.70","car_ap_0.30","recall@0.50_log"
    ]
    with open(final_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerow({
            "tag": tag,
            "score_thresh": s, "nms_thresh": n,
            "frames": best.get("frames"),
            "det_per_frame": detpf,
            "total_det": best.get("total_det"),
            "recall_rcnn_0.5": rc5,
            "recall_rcnn_0.3": rc3,
            "mAP@0.50": mp,
            "eval_dir": eval_dir,
            "car_ap_0.50": eval_metrics.get("car_ap_0.50"),
            "car_ap_0.70": eval_metrics.get("car_ap_0.70"),
            "car_ap_0.30": eval_metrics.get("car_ap_0.30"),
            "recall@0.50_log": eval_metrics.get("recall@0.50_log"),
        })

    # 3) 写最终说明
    md = os.path.join(outdir, "final_summary.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# Final Summary ({today})\n\n")
        f.write("**目的**：产出可收尾、可复现实验的固定阈值评测与指标表。\n\n")
        f.write("## 选型结果\n")
        f.write(f"- 选择方式：{mode}\n")
        f.write(f"- 最佳组合：`{tag}`\n")
        f.write(f"- SCORE_THRESH={s}, NMS_THRESH={n}\n\n")

        f.write("## 关键指标（来自 sweep 与固定评测）\n")
        f.write(f"- frames={best.get('frames')}, det/frame={detpf}, total_det={best.get('total_det')}\n")
        if rc5 is not None: f.write(f"- recall@0.5={rc5}\n")
        if rc3 is not None: f.write(f"- recall@0.3={rc3}\n")
        if mp  is not None: f.write(f"- mAP@0.50={mp}\n")
        if eval_dir:
            f.write(f"- 固定评测目录：`{eval_dir}`\n")
        if eval_metrics:
            if 'car_ap_0.50' in eval_metrics: f.write(f"- Car AP@0.50={eval_metrics['car_ap_0.50']}\n")
            if 'car_ap_0.70' in eval_metrics: f.write(f"- Car AP@0.70={eval_metrics['car_ap_0.70']}\n")
            if 'car_ap_0.30' in eval_metrics: f.write(f"- Car AP@0.30={eval_metrics['car_ap_0.30']}\n")
            if 'recall@0.50_log' in eval_metrics: f.write(f"- Recall@0.50(log)={eval_metrics['recall@0.50_log']}\n")
        f.write("\n")

        f.write("## 复现实验关键信息\n")
        f.write(f"- CFG: `{CFG}`\n- CKPT: `{CKPT}`\n")
        f.write(f"- INFO(train): {INFO_TRAIN}\n- INFO(test): {INFO_TEST}\n\n")

        f.write("## 备注\n")
        f.write("- 若 `grid_s0.60_*` 等组合出现“有召回但输出为 0”，属于阈值过严，已在筛选阶段剔除。\n")
        f.write("- 若需要把最佳阈值写回 YAML 作为默认推理值，可后续加一个 patch 脚本（我可以提供）。\n")

    print(f"\n✅ 收尾完成：\n- {final_csv}\n- {md}\n")
    print("（可直接把 CSV + MD 放进报告/提交物）")

if __name__ == "__main__":
    main()
