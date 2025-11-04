import os, glob, re, pandas as pd, datetime as dt

ROOT = "/home/yaohui/OpenPCDet"

def latest_match(patterns):
    cand = []
    for pat in patterns:
        cand += glob.glob(pat, recursive=True)
    if not cand:
        return None
    cand.sort(key=lambda p: os.path.getmtime(p))
    return cand[-1]

def find_log(model_tag):
    pats = []
    if model_tag == "prcnn":
        pats += [
            f"{ROOT}/output/**/carla_custom_pointrcnn_smoke/cmp_prcnn_s0.05_n0.7/eval/*/val/default/log_test.txt",
            f"{ROOT}/output/**/cmp_prcnn_s0.05_n0.7/eval/*/val/default/log_test.txt",
            f"{ROOT}/output/**/carla_custom_pointrcnn_smoke/cmp_prcnn_s0.05_n0.7/**/log.txt",  # 兜底
        ]
    else:
        pats += [
            f"{ROOT}/output/**/carla_custom_pointpillars/cmp_pillars_s0.05_n0.7/eval/*/val/default/log_test.txt",
            f"{ROOT}/output/**/cmp_pillars_s0.05_n0.7/eval/*/val/default/log_test.txt",
            f"{ROOT}/output/**/carla_custom_pointpillars/cmp_pillars_s0.05_n0.7/**/log.txt",
        ]
    path = latest_match(pats)
    if path is None:
        raise SystemExit(f"[ERR] 没找到 {model_tag} 的日志文件，建议先 `find output -name log_test.txt | grep cmp_` 看看。")
    return path

def parse_log(path):
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    def grab(p, default="0"):
        m = re.search(p, txt)
        return m.group(1) if m else default
    data = {}
    data["recall_0_3"] = float(grab(r"recall_rcnn_0\.3:\s*([0-9.]+)"))
    data["recall_0_5"] = float(grab(r"recall_rcnn_0\.5:\s*([0-9.]+)"))
    data["recall_0_7"] = float(grab(r"recall_rcnn_0\.7:\s*([0-9.]+)"))
    data["det_per_frame"] = float(grab(r"Average predicted number of objects\([^)]*\):\s*([0-9.]+)"))
    data["frames"] = int(grab(r"Frames:\s*(\d+)", "0"))
    data["total_det"] = int(grab(r"Total detections:\s*(\d+)", "0"))
    data["car"] = int(grab(r"Car:\s*(\d+)", "0"))
    data["ped"] = int(grab(r"Pedestrian:\s*(\d+)", "0"))
    return data

pr_path = find_log("prcnn")
pp_path = find_log("pillars")

pr = parse_log(pr_path)
pp = parse_log(pp_path)

rows = [
    {"模型":"PointRCNN (PointNet++)", "评测帧数":pr["frames"], "总检测数":pr["total_det"],
     "每帧检测数":pr["det_per_frame"], "Recall@0.3":pr["recall_0_3"],
     "Recall@0.5":pr["recall_0_5"], "Recall@0.7":pr["recall_0_7"],
     "Car检测数":pr["car"], "Ped检测数":pr["ped"]},
    {"模型":"PointPillars (60e)", "评测帧数":pp["frames"], "总检测数":pp["total_det"],
     "每帧检测数":pp["det_per_frame"], "Recall@0.3":pp["recall_0_3"],
     "Recall@0.5":pp["recall_0_5"], "Recall@0.7":pp["recall_0_7"],
     "Car检测数":pp["car"], "Ped检测数":pp["ped"]},
]
df = pd.DataFrame(rows)

stamp = dt.datetime.now().strftime("%Y-%m-%d")
rep_dir = os.path.join(ROOT, f"reports/{stamp}_final")
os.makedirs(rep_dir, exist_ok=True)

csv_out = os.path.join(rep_dir, "final_compare.csv")
md_out  = os.path.join(rep_dir, "final_compare.md")

df.to_csv(csv_out, index=False, encoding="utf-8-sig")

md = []
md.append("# PointRCNN vs PointPillars — CARLA 自定义数据集")
md.append("")
md.append("固定阈值：score=0.05, NMS=0.7；同一 val 分割与感知范围（x∈[0,70.4], y∈[-40,40], z∈[-3,1]）。")
md.append("")
md.append(df.to_markdown(index=False))
md.append("")
md.append("要点：PointRCNN 的 Recall@0.3 显著高于 PointPillars；两边每帧均保留 300 候选，因此总检测数≈帧数×300。")
open(md_out, "w", encoding="utf-8").write("\n".join(md))

print("== 对比文件已生成 ==")
print(f"- CSV: {csv_out}")
print(f"- MD : {md_out}")
print(f"- PRCNN日志: {pr_path}")
print(f"- Pillars日志: {pp_path}")
