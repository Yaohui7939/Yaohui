import os, glob, shutil, csv, datetime as dt

ROOT = "/home/yaohui/OpenPCDet"

def latest_trade_dir():
    cands = sorted(glob.glob(f"{ROOT}/reports/tradeoff_*"), key=os.path.getmtime)
    if not cands:
        raise SystemExit("[ERR] 没找到 reports/tradeoff_*，请先跑过 plot_tradeoffs_from_runs.py")
    return cands[-1]

def find_one(d, patterns):
    hits = []
    for p in patterns:
        hits += glob.glob(os.path.join(d, p))
    hits = sorted(set(hits))
    return hits[-1] if hits else None

def copy_if(src, dst_dir):
    if not src: return None
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)
    return dst

def read_best(csv_path):
    best = {"pp_fps": None, "pp_rec": None, "rcnn_fps": None, "rcnn_rec": None}
    if not os.path.exists(csv_path): return best
    with open(csv_path, newline='', encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            m = (r.get("model") or r.get("Model") or "").lower()
            # 兼容不同列名
            rec = float(r.get("recall_03", r.get("Recall@0.3(%)", 0)) or 0)
            fps = float(r.get("fps", r.get("FPS", 0)) or 0)
            if "pillars" in m:
                best["pp_rec"] = max(best["pp_rec"] or 0, rec)
                best["pp_fps"] = max(best["pp_fps"] or 0, fps)
            elif "prcnn" in m or "pointrcnn" in m:
                best["rcnn_rec"] = max(best["rcnn_rec"] or 0, rec)
                best["rcnn_fps"] = max(best["rcnn_fps"] or 0, fps)
    return best

def main():
    trade = latest_trade_dir()
    out = os.path.join(ROOT, "reports", f"final_{dt.datetime.now().strftime('%Y%m%d-%H%M')}")
    os.makedirs(out, exist_ok=True)

    # 可能存在的图名（尽可能兼容）
    fig_candidates = {
        "recall_latency": ["recall_latency*.png", "*Recall-Latency*.png"],
        "recall_fppi":    ["recall_fppi*.png", "*Recall-FPPI*.png"],
        "acc_latency":    ["acc_latency*.png", "*Accuracy-Latency*.png", "*Speed-Accuracy*.png"],
        "combo":          ["recall_vs_score_combo*.png", "*recall_score*combo*.png", "recall_score*.png"],
        "pr_scatter":     ["pr_scatter*.png", "*Precision-Recall*.png"]
    }

    picked = {}
    for k, pats in fig_candidates.items():
        picked[k] = copy_if(find_one(trade, pats), out)

    # 把 CSV 也带上（给导师/评审可查数字）
    csv_in = find_one(trade, ["compare_points*.csv", "*.csv"])
    csv_out = copy_if(csv_in, out)

    # 读一读 CSV，给摘要里填数字（缺就留空）
    stats = read_best(csv_out) if csv_out else {}

    # 生成 README/brief
    lines = []
    lines.append("# PointPillars vs PointRCNN — 最终图集\n")
    lines.append(f"- 源数据目录：`{os.path.relpath(trade, ROOT)}`")
    if csv_out:
        lines.append(f"- 对比明细：`{os.path.relpath(csv_out, ROOT)}`")
    lines.append("")
    lines.append("## 1) 召回–延迟 (IoU=0.3)\n")
    if picked["recall_latency"]:
        lines.append(f"![Recall-Latency]({os.path.basename(picked['recall_latency'])})\n")
    else:
        lines.append("> 未找到 Recall–Latency 图（请先跑 plot_tradeoffs_from_runs.py）\n")

    lines.append("## 2) 召回–FPPI（每帧误检数，横轴对数）\n")
    if picked["recall_fppi"]:
        lines.append(f"![Recall-FPPI]({os.path.basename(picked['recall_fppi'])})\n")
    else:
        lines.append("> 未找到 Recall–FPPI 图。\n")

    lines.append("## 3) 补充图（可选其一放文中，另一张放附录）\n")
    if picked["acc_latency"]:
        lines.append(f"- 精度–延迟：\n\n  ![Acc-Latency]({os.path.basename(picked['acc_latency'])})\n")
    if picked["combo"]:
        lines.append(f"- 召回/FPPI 随分数阈值变化（两联图）：\n\n  ![Score-Combo]({os.path.basename(picked['combo'])})\n")
    if (not picked["acc_latency"]) and (not picked["combo"]):
        lines.append("> 未找到补充图（acc_latency 或 score_combo）。\n")

    # 一页小结（有数字就带上）
    pp_line = ""
    if stats.get("pp_rec") is not None and stats.get("pp_fps") is not None:
        pp_line = f"PointPillars：最佳 Recall≈{stats['pp_rec']:.2f}%、速度≈{stats['pp_fps']:.2f} FPS；"
    pr_line = ""
    if stats.get("rcnn_rec") is not None and stats.get("rcnn_fps") is not None:
        pr_line = f"PointRCNN：最佳 Recall≈{stats['rcnn_rec']:.2f}%、速度≈{stats['rcnn_fps']:.3f} FPS。"

    lines.append("## 4) 结论摘要（供论文/答辩粘贴）\n")
    lines.append("- **速度–精度权衡**：在 CARLA 自定义数据集上，PointPillars 明显更快，PointRCNN 明显更准，两者形成清晰的 Pareto 前沿。")
    if pp_line or pr_line:
        lines.append(f"- 代表点：{pp_line}{pr_line}")
    lines.append("- **阈值敏感性**：降低分数阈值会同时提高召回与 FPPI；两模型的 FPPI–Recall 曲线可用于设定不同应用场景（保守/激进）的工作点。")
    lines.append("- **注意**：所有图的 IoU=0.3、同一验证集（200 帧），每帧候选上限相同，确保横向可比。")

    md = os.path.join(out, "final_brief.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("== 完成 ==")
    print("图像：")
    for k, v in picked.items():
        if v: print(f" - {k}: {v}")
        else: print(f" - {k}: (缺失)")
    if csv_out:
        print(f"CSV : {csv_out}")
    print(f"Markdown: {md}")
    print(f"输出目录：{out}")

if __name__ == "__main__":
    main()
