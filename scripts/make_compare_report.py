#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, re, argparse, subprocess, datetime, csv, glob, sys

ROOT = "/home/yaohui/OpenPCDet"

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def find_first(paths):
    for p in paths:
        if p and os.path.exists(p): return p
    return None

def auto_find_pillars_ckpt():
    cands = sorted(glob.glob(os.path.join(ROOT, "output", "**", "*pointpillars*", "ckpt", "checkpoint_epoch_*.pth"), recursive=True))
    return cands[-1] if cands else None

def auto_find_pillars_cfg():
    cands = [
        os.path.join(ROOT, "carla_pp_prcnn_benchmark/training/cfgs/carla_custom_pointpillars_smoke.yaml"),
        os.path.join(ROOT, "carla_pp_prcnn_benchmark/training/cfgs/carla_pointpillars_smoke.yaml"),
        os.path.join(ROOT, "tools/cfgs/custom_models/pointpillars.yaml"),
    ]
    return find_first(cands)

def grep_eval_metrics(eval_dir):
    txt = ""
    for fn in ["log_test.txt", "log_eval.txt"]:
        p = os.path.join(eval_dir, fn)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            break
    if not txt: return {}

    def mfloat(pattern):
        m = re.search(pattern, txt)
        return float(m.group(1)) if m else None

    out = {}
    out["recall_roi_0.3"] = mfloat(r"recall_roi_0\.3:\s*([0-9.]+)")
    out["recall_rcnn_0.3"] = mfloat(r"recall_rcnn_0\.3:\s*([0-9.]+)")
    out["recall_roi_0.5"] = mfloat(r"recall_roi_0\.5:\s*([0-9.]+)")
    out["recall_rcnn_0.5"] = mfloat(r"recall_rcnn_0\.5:\s*([0-9.]+)")
    out["recall_roi_0.7"] = mfloat(r"recall_roi_0\.7:\s*([0-9.]+)")
    out["recall_rcnn_0.7"] = mfloat(r"recall_rcnn_0\.7:\s*([0-9.]+)")
    out["det_per_frame"]  = mfloat(r"Average predicted number of objects\(.*\):\s*([0-9.]+)")
    # Frames / total / per-class
    m = re.search(r"Frames:\s*(\d+),\s*Total detections:\s*(\d+)", txt)
    if m:
        out["frames"] = int(m.group(1)); out["total_det"] = int(m.group(2))
    car = re.search(r"\bCar:\s*(\d+)", txt); ped = re.search(r"\bPedestrian:\s*(\d+)", txt)
    if car: out["car_cnt"] = int(car.group(1))
    if ped: out["ped_cnt"] = int(ped.group(1))
    # AP（三类可选）
    for k in ("0.70","0.50","0.30"):
        m = re.search(rf"Car\s+AP@0\.70,\s*0\.50,\s*0\.30:\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", txt)
        if m:
            out["car_ap_0.70"] = float(m.group(1))
            out["car_ap_0.50"] = float(m.group(2))
            out["car_ap_0.30"] = float(m.group(3))
            break
    return out

def most_recent_dir_named(base, name):
    best, mt = "", -1
    for r, ds, fs in os.walk(base):
        for d in ds:
            if d == name:
                p = os.path.join(r, d); t = os.path.getmtime(p)
                if t > mt: best, mt = p, t
    return best

def run_eval(model_tag, cfg, ckpt, score, nms, extra_tag):
    cmd = [
        "python","-u","tools/test.py",
        "--cfg_file", cfg,
        "--ckpt", ckpt,
        "--batch_size","1","--workers","0",
        "--extra_tag", extra_tag,
        "--set",
        "MODEL.POST_PROCESSING.SCORE_THRESH", str(score),
        "MODEL.POST_PROCESSING.NMS_CONFIG.NMS_POST_MAXSIZE","300",
        "MODEL.POST_PROCESSING.NMS_CONFIG.NMS_THRESH", str(nms),
    ]
    print(f"\n[{model_tag}] 执行：\n", " ".join(cmd), "\n", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    out_root = os.path.join(ROOT, "output")
    eval_dir = most_recent_dir_named(out_root, extra_tag)
    metrics = grep_eval_metrics(eval_dir) if eval_dir else {}
    return eval_dir, metrics

def main():
    ap = argparse.ArgumentParser()
    # 默认使用你已跑通的 PRCNN 配置
    ap.add_argument("--cfg_pr",  default="carla_pp_prcnn_benchmark/training/cfgs/carla_custom_pointrcnn_smoke.yaml")
    ap.add_argument("--ckpt_pr", default="output/training/cfgs/carla_custom_pointrcnn_smoke/carla_prcnn_dbg/ckpt/checkpoint_epoch_2.pth")
    # PointPillars 自动探测，找不到再手动传
    ap.add_argument("--cfg_pp",  default=None, help="PointPillars cfg 路径（找不到会自动猜测常见路径）")
    ap.add_argument("--ckpt_pp", default=None, help="PointPillars ckpt 路径（找不到会在 output/**/pointpillars/**/ckpt/ 下自动寻找最新）")
    # 统一评测口径（默认与当前 PRCNN 最优一致）
    ap.add_argument("--score", type=float, default=0.05)
    ap.add_argument("--nms",   type=float, default=0.70)
    ap.add_argument("--skip_pr", action="store_true", help="已有 PRCNN 固定评测就跳过再跑")
    args = ap.parse_args()

    cfg_pp  = args.cfg_pp  or auto_find_pillars_cfg()
    ckpt_pp = args.ckpt_pp or auto_find_pillars_ckpt()
    if not cfg_pp or not ckpt_pp:
        print("⚠️ 找不到 PointPillars 的 cfg 或 ckpt。请补充参数，例如：\n"
              "  python scripts/make_compare_report.py "
              f"--cfg_pp <你的PP cfg.yaml> --ckpt_pp <.../checkpoint_epoch_X.pth>\n"
              "常见 cfg 候选：carla_custom_pointpillars_smoke.yaml / carla_pointpillars_smoke.yaml\n", file=sys.stderr)
        sys.exit(2)

    today = datetime.date.today().strftime("%Y-%m-%d")
    outdir = os.path.join(ROOT, "reports", f"{today}_final")
    ensure_dir(outdir)

    rows = []

    # A) PointRCNN（PointNet++ backbone）
    pr_eval_dir, pr = "", {}
    if not args.skip_pr:
        pr_eval_dir, pr = run_eval("PointRCNN", args.cfg_pr, args.ckpt_pr, args.score, args.nms, f"cmp_prcnn_s{args.score}_n{args.nms}")
    else:
        # 若跳过执行，可从你之前 final 目录里抓最近一次
        pr_eval_dir = most_recent_dir_named(os.path.join(ROOT,"output"), "final_grid_s0.05_n0.70") or ""
        pr = grep_eval_metrics(pr_eval_dir) if pr_eval_dir else {}
    rows.append({
        "model": "PointRCNN(PointNet++)",
        "score": args.score, "nms": args.nms,
        "frames": pr.get("frames"), "det/frame": pr.get("det_per_frame"),
        "total_det": pr.get("total_det"),
        "recall@0.3": pr.get("recall_rcnn_0.3"),
        "recall@0.5": pr.get("recall_rcnn_0.5"),
        "recall@0.7": pr.get("recall_rcnn_0.7"),
        "car_cnt": pr.get("car_cnt"), "ped_cnt": pr.get("ped_cnt"),
        "eval_dir": pr_eval_dir
    })

    # B) PointPillars（同口径）
    pp_eval_dir, pp = run_eval("PointPillars", cfg_pp, ckpt_pp, args.score, args.nms, f"cmp_pillars_s{args.score}_n{args.nms}")
    rows.append({
        "model": "PointPillars",
        "score": args.score, "nms": args.nms,
        "frames": pp.get("frames"), "det/frame": pp.get("det_per_frame"),
        "total_det": pp.get("total_det"),
        "recall@0.3": pp.get("recall_rcnn_0.3") or pp.get("recall_roi_0.3"),
        "recall@0.5": pp.get("recall_rcnn_0.5") or pp.get("recall_roi_0.5"),
        "recall@0.7": pp.get("recall_rcnn_0.7") or pp.get("recall_roi_0.7"),
        "car_cnt": pp.get("car_cnt"), "ped_cnt": pp.get("ped_cnt"),
        "eval_dir": pp_eval_dir
    })

    # 写 CSV
    cmp_csv = os.path.join(outdir, "final_compare.csv")
    with open(cmp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # 写 MD 小结
    cmp_md = os.path.join(outdir, "final_compare.md")
    def fmt(x):
        return "NA" if x is None else (f"{x:.6f}" if isinstance(x, float) else str(x))
    with open(cmp_md, "w", encoding="utf-8") as f:
        f.write("# PointNet++ (PointRCNN) vs PointPillars — CARLA 固定评测对比\n\n")
        f.write(f"- 统一阈值：SCORE_THRESH={args.score}, NMS_THRESH={args.nms}\n\n")
        for r in rows:
            f.write(f"## {r['model']}\n")
            f.write(f"- frames={fmt(r['frames'])}, det/frame={fmt(r['det/frame'])}, total_det={fmt(r['total_det'])}\n")
            f.write(f"- recall@0.3={fmt(r['recall@0.3'])}, recall@0.5={fmt(r['recall@0.5'])}, recall@0.7={fmt(r['recall@0.7'])}\n")
            if r['eval_dir']: f.write(f"- eval_dir: `{r['eval_dir']}`\n")
            f.write("\n")
        # 简单结论（以 recall@0.5 为主）
        a, b = rows
        a05 = a['recall@0.5'] or 0.0; b05 = b['recall@0.5'] or 0.0
        better = a['model'] if (a05 >= b05) else b['model']
        f.write(f"**结论（以 recall@0.5 对比）：** {better} 更高。\n")

    print(f"\n✅ 对比完成：\n- {cmp_csv}\n- {cmp_md}\n")
    print("（这两份就是“可收尾”的并排对比结论与表格）")

if __name__ == "__main__":
    main()
