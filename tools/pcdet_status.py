import os, sys, json, glob, pickle, hashlib, time
from pathlib import Path
print("="*65)
print(" OpenPCDet / nuScenes 状态体检（纯 Python）")
print("="*65)

repo = Path(__file__).resolve().parents[1]
data = Path("/data/nuScenes")
ckpt = repo / "checkpoints" / "cbgs_pp_multihead_nuscenes.pth"

# 0) 环境信息
print("\n[0] 环境信息")
print(" - Python :", sys.version.split()[0])
try:
    import torch
    print(" - Torch  :", torch.__version__)
    print(" - CUDA   :", getattr(torch.version, "cuda", None))
    print(" - CUDA可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print(" - GPU    :", torch.cuda.get_device_name(0))
except Exception as e:
    print(" - Torch 检测异常：", e)
conda_env = os.environ.get("CONDA_DEFAULT_ENV")
print(" - Conda  :", conda_env or "<未检测到>")
if conda_env != "pcdet":
    print("   ⚠️ 建议先执行：conda activate pcdet")

# 1) 数据目录
print("\n[1] nuScenes 目录检查 ->", data)
if not data.exists():
    print(" - 未找到 /data/nuScenes 目录。")
else:
    for d in ["samples","sweeps","maps","v1.0-mini","v1.0-trainval"]:
        p = data/d
        print(f" - {'存在' if p.exists() else '缺失'}：{d}")
    # 统计 LIDAR_TOP 数量（样本与 sweeps）
    def count(pattern):
        return len(glob.glob(str(pattern), recursive=True))
    n_samples = count(data/"samples/LIDAR_TOP/*.pcd.bin")
    n_sweeps  = count(data/"sweeps/LIDAR_TOP/*.pcd.bin")
    print(f" - LIDAR_TOP 计数：samples={n_samples} ，sweeps={n_sweeps}")
    # 元数据文件
    for ver in ["v1.0-mini","v1.0-trainval"]:
        meta = data/ver/"scene.json"
        print(f" - {ver} 元数据：", "✓" if meta.exists() else "✗", meta)

# 2) info PKL
print("\n[2] info PKL 摘要")
info_paths = [
    repo/"data/nuscenes/v1.0-mini/nuscenes_infos_train.pkl",
    repo/"data/nuscenes/v1.0-mini/nuscenes_infos_val.pkl",
    repo/"data/nuscenes/v1.0-trainval/nuscenes_infos_train.pkl",
    repo/"data/nuscenes/v1.0-trainval/nuscenes_infos_val.pkl",
    repo/"data/nuscenes/v1.0-trainval/nuscenes_infos_val_available.pkl",  # 你的子集
]
def brief(p: Path):
    if not p.exists():
        print(" - 缺失：", p)
        return False
    try:
        with p.open("rb") as f:
            infos = pickle.load(f)
        n = len(infos) if hasattr(infos,'__len__') else -1
        print(f" - 存在：{p} | 条目数: {n}")
        return True
    except Exception as e:
        print(" - 读取失败：", p, "|", e)
        return False
ok_mini_info = any(str(p).endswith("/v1.0-mini/nuscenes_infos_val.pkl") and p.exists() for p in info_paths)
for p in info_paths: brief(p)

# 3) 官方权重与 MD5
print("\n[3] 官方 CBGS(PointPillars) 权重")
if ckpt.exists():
    def md5(path):
        h = hashlib.md5()
        with open(path,'rb') as f:
            for chunk in iter(lambda: f.read(1<<20), b""):
                h.update(chunk)
        return h.hexdigest()
    md5v = md5(ckpt)
    print(" - 已找到：", ckpt)
    print(" - MD5   ：", md5v, "(期望 33a3f7b1b2e92e63c68769ce3f7e2bda)")
else:
    print(" - 未找到：", ckpt)

# 4) 历史评测提要（NDS/mAP）
print("\n[4] 历史评测（如有）")
outs = sorted(glob.glob(str(repo/"output/**/eval/**/val/default/eval.txt"), recursive=True), key=os.path.getmtime, reverse=True)
outs += sorted(glob.glob(str(repo/"output/**/eval/**/val/default/result.json"), recursive=True), key=os.path.getmtime, reverse=True)
if not outs:
    print(" - 暂无评测文件")
else:
    for p in outs[:3]:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p)))
        print(" -", ts, "->", p)
        try:
            if p.endswith("eval.txt"):
                txt = Path(p).read_text(errors="ignore")
                import re
                m_nds = re.search(r"NDS[:=]\s*([0-9.]+)", txt)
                m_map = re.search(r"\bmAP[:=]\s*([0-9.]+)", txt)
                if m_nds or m_map:
                    print("   摘要: NDS", m_nds.group(1) if m_nds else "?", "| mAP", m_map.group(1) if m_map else "?")
            else:
                js = json.loads(Path(p).read_text())
                print("   摘要:", "NDS", js.get("NDS"), "| mAP", js.get("mAP") or js.get("mean_ap"))
        except Exception as e:
            print("   解析失败：", e)

# 5) 下一步建议（自动判定）
print("\n[5] 下一步建议")
has_mini_meta = (data/"v1.0-mini/scene.json").exists()
has_ckpt = ckpt.exists()
if has_mini_meta and ok_mini_info and has_ckpt:
    print(" ✅ 条件齐备，直接评测 nuScenes-mini：")
    print("    python -u tools/test.py --cfg_file cfgs/nuscenes_models/cbgs_pp_multihead.yaml \\")
    print("      --batch_size 4 --workers 4 --ckpt checkpoints/cbgs_pp_multihead_nuscenes.pth \\")
    print("      --launcher none --set DATA_CONFIG.VERSION v1.0-mini --set DATA_CONFIG.DATA_PATH /data/nuScenes")
else:
    if not has_mini_meta:
        print(" - 缺 v1.0-mini 元数据/结构，请按 mini 下载与解压。")
    if not ok_mini_info:
        print(" - 缺 mini info，请生成：")
        print("    python -m pcdet.datasets.nuscenes.nuscenes_dataset --func create_nuscenes_infos --dataset_version v1.0-mini --root_path /data/nuScenes")
    if not has_ckpt:
        print(" - 缺官方权重，请下载：")
        print("    wget https://github.com/open-mmlab/OpenPCDet/releases/download/v0.5.0/cbgs_pp_multihead_nuscenes.pth -O", ckpt)
print("\n完成。")
print("="*65)
