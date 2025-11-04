
# CARLA PointPillars vs PointRCNN Benchmark (恶劣天气鲁棒性)

本工程在你的现有环境（WSL2 + CARLA 0.9.16 + OpenPCDet 0.5.2 + Torch 2.0.1 + cu118 + spconv 2.3.8）下，
提供从**采集 → 标注（Custom3D infos）→ 训练 → 评测 → 出图**的一键流程。

> 说明：我们采用 **OpenPCDet 的 Custom3DDataset**，避免 KITTI 相机坐标系的繁琐转换。
> 采集阶段会生成点云 + LIDAR 坐标系的 3D 盒子，并构建 `infos_{train,val}.pkl` 供 OpenPCDet 使用。

---

## 快速开始

### 0) 先把宿主机地址固化（或直接用 `--auto-host`）
```bash
export CARLA_HOST=172.20.32.1
export CARLA_PORTS=2000,2001,2002
```

### 1) 采集 CARLA 数据（约 2k 帧，按天气/强度均衡，10Hz，每 3 帧采 1）
```bash
# 在你的 conda 环境 pcdet 下
python scripts/collect_carla.py \
  --out ./data/raw \
  --fps 10 \
  --sample-every 3 \
  --segments-per-cond 5 \
  --frames-per-seg 40 \
  --town Town10HD_Opt \
  --host ${CARLA_HOST:-172.20.32.1} --port 2000 \
  --seed 123
```

### 2) 构建 Custom3D infos 并划分 train/val（1800/200）
```bash
python scripts/build_custom_infos.py --raw ./data/raw --out ./data/custom_infos --val-ratio 0.10 --by-scene
# 结果： data/custom_infos/infos_train.pkl, infos_val.pkl, meta.jsonl
```

> 说明：`--by-scene` 表示按“片段”为单位划分，避免相邻帧泄漏。

### 3) 训练 PointPillars / PointRCNN
请确认 `OpenPCDet` 路径（默认 `~/OpenPCDet`），如不同请将环境变量 `OPCDET_ROOT` 指向你的目录。

```bash
bash training/train_pointpillars.sh
bash training/train_pointrcnn.sh
```

### 4) 评测（全局 mAP + 按天气/强度子集）
```bash
# 运行后会在 reports/ 里生成 metrics.csv 和若干子集评测结果
python training/eval_all.py
```

### 5) 出图（两张折线图）
- **鲁棒性曲线**：天气强度 vs mAP/ΔmAP（两条模型线，或每类多线）
- **速度-精度权衡**：延迟/FPS vs mAP

```bash
python plots/plot_robustness.py --metrics ./reports/metrics.csv --out ./reports/robustness.png
python plots/plot_speed_accuracy.py --metrics ./reports/metrics.csv --out ./reports/speed_accuracy.png
```

可选：单模型延迟测试（需要传入你的 ckpt 路径）：
```bash
python training/latency_profiler.py \
  --cfg training/cfgs/carla_custom_pointpillars.yaml \
  --ckpt /path/to/pp_model.pth \
  --infos ./data/custom_infos/infos_val.pkl \
  --samples 50
```

---

## 数据与标签格式（Custom3D）

- 点云：`data/raw/{scene_id}/{frame_idx}.bin`，`float32`，形状 `N×4`，通道：`x,y,z,intensity`。
- 标注：在构建 infos 时直接写入 `gt_boxes_lidar (N,7), names (N)`：
  - 盒子参数 `(x, y, z, dx, dy, dz, yaw)`，**LIDAR 坐标系**（x 前, y 左, z 上）。
  - 类别：`Car` / `Pedestrian`（可扩展 `Cyclist`）。
- 元数据：`data/custom_infos/meta.jsonl`，含 `scene_id / frame_id / weather / intensity / town` 等。

> 注意：CARLA 内部坐标使用 `x 前, y 右, z 上`，因此我们在写入时做了 `y := -y` 的变换，并将 `yaw := -yaw`，以匹配 OpenPCDet 的 LIDAR 左手系约定。

---

## 配置与可调参数

- 采集：LiDAR 64 线、70m 范围、10Hz、轻噪声；可在 `scripts/collect_carla.py` 顶部参数修改。
- 训练脚本已按 **8GB 显存** 调整 batch 与 voxel 参数；如遇 OOM，请把 batch 再降 1。
- 评测脚本会为每种天气子集生成**临时 YAML**，分别调用 `tools/test.py` 计算 mAP。

---

## 依赖与版本建议（与你当前环境匹配）

- Python 3.10.x
- PyTorch 2.0.1 + cu118
- spconv 2.3.8
- OpenPCDet 0.5.2（你当前版本：`0.5.2+b6fbf07`）
- CARLA 0.9.16 Python API
- numpy 1.23.x, matplotlib 3.5.x, open3d 0.17.x, numba 0.56.x

> 强烈建议冻结版本：
> ```bash
> conda env export --from-history > environment_base.yml
> python -m pip freeze > requirements-lock.txt
> ```

---

## 常见问题

- **2001/2002 端口超时**：正常，这两端口不是 RPC 接口；只要 2000 正常握手即可。
- **KITTI vs Custom3D**：我们用 Custom3D，减少坐标/相机几何复杂度；若必须导出 KITTI，可参考 `scripts/kitti_export.py`（示例骨架）。
- **类别不均衡**：采集时可提高 `vehicle_density / walker_density`；训练时可启用 class-balanced loss（高级用法，暂未默认开启）。

