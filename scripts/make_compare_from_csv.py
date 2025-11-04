import os, re, pandas as pd, datetime as dt
root = "/home/yaohui/OpenPCDet"
csv_path = os.path.join(root, "logs/sweep_summary.csv")
df = pd.read_csv(csv_path)

def pick_row(df, keyword):
    mask = df.apply(lambda r: any(keyword in str(v) for v in r.values), axis=1)
    sub = df[mask]
    if sub.empty: raise SystemExit(f"[ERR] 在 {csv_path} 里找不到关键词：{keyword}")
    return sub.iloc[-1].to_dict()

r_prcnn = pick_row(df, "cmp_prcnn_s0.05_n0.7")
r_pp    = pick_row(df, "cmp_pillars_s0.05_n0.7")

def get(d, k, default=None): 
    for kk in [k, k.upper(), k.lower()]: 
        if kk in d: return d[kk]
    return default

cols = [
    ("frames",          "评测帧数"),
    ("total_det",       "总检测数"),
    ("det_per_frame",   "每帧检测数"),
    ("recall_rcnn_0.3", "Recall@0.3"),
    ("recall_rcnn_0.5", "Recall@0.5"),
    ("recall_rcnn_0.7", "Recall@0.7"),
]

def to_row(tag, d):
    return {
        "模型": tag,
        "评测帧数":       get(d, "frames", 0),
        "总检测数":       get(d, "total_det", 0),
        "每帧检测数":     round(float(get(d, "det_per_frame", get(d,"det/frame",0))), 3),
        "Recall@0.3":     float(get(d,"recall_rcnn_0.3",0)),
        "Recall@0.5":     float(get(d,"recall_rcnn_0.5",0)),
        "Recall@0.7":     float(get(d,"recall_rcnn_0.7",0)),
    }

out_rows = [to_row("PointRCNN (PointNet++)", r_prcnn),
            to_row("PointPillars (60e)",     r_pp)]
cmp_df = pd.DataFrame(out_rows)

stamp = dt.datetime.now().strftime("%Y-%m-%d")
rep_dir = os.path.join(root, f"reports/{stamp}_final")
os.makedirs(rep_dir, exist_ok=True)

csv_out = os.path.join(rep_dir, "final_compare.csv")
md_out  = os.path.join(rep_dir, "final_compare.md")

cmp_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

# 生成 Markdown 摘要（含数据设置，便于“收尾”直接放报告）
md = []
md.append("# PointRCNN vs PointPillars — CARLA 自定义数据集 对比（可交付）")
md.append("")
md.append("**数据设置**：")
md.append("- 训练/验证帧数：train≈1800，val=200（以你记录卡为准）")
md.append("- 感知范围：x∈[0,70.4]m, y∈[-40,40]m, z∈[-3,1]m")
md.append("- 类别：Car, Pedestrian")
md.append("- 评测口径：score=0.05，NMS=0.7，PRCNN 与 Pillars 一致")
md.append("")
md.append("**并排结果（节选）**：")
md.append("")
md.append(cmp_df.to_markdown(index=False))
md.append("")
md.append("**备注**：本对比基于 `logs/sweep_summary.csv` 中的两条运行记录：")
md.append("- PRCNN 运行标记：`cmp_prcnn_s0.05_n0.7`")
md.append("- Pillars 运行标记：`cmp_pillars_s0.05_n0.7`")
md.append("")
md.append("路径：")
md.append(f"- CSV：`{csv_out}`")
md.append(f"- MD ：`{md_out}`")
open(md_out, "w", encoding="utf-8").write("\n".join(md))
print(f"已生成：\n- {csv_out}\n- {md_out}")
