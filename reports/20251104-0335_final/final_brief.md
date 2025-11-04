# PointPillars vs PointRCNN — 最终小结（CARLA / Custom3D）

**工作点推荐（仅在一致性校验 OK 时采用）**
- **PointRCNN**：Frames=?
- **PointPillars**：Frames=?

> 口径：IoU=0.3；每帧保留 Top-300 候选；Latency = `sec_per_example`；FPPI = 误报数 / 帧。

---

## 1. Recall–Latency（主图）
![Recall–Latency](1_recall_latency.png)

**解读**：Pillars 位于极低延迟端（~0.05–0.1s/帧）但召回很低；PRCNN 召回 ~41–42% 但延迟高（12–17s/帧）。两者形成明显的速度–精度 Pareto 前沿。

---

## 2. Recall–FPPI（误报预算）
![Recall–FPPI](2_recall_fppi.png)

**解读**：在相同 FPPI（误报/图像）预算下，PRCNN 曲线整体显著高于 Pillars，说明在限制误报时 PRCNN 仍覆盖更多真目标。

---

## 3. 阈值行为（诊断）
_（无 score panel 图，可忽略）_

**解读**：PRCNN 提高置信阈值主要降低误报（FPPI），召回几乎不变；Pillars 提高阈值则召回快速下滑。

---

## 数据一致性校验（来自 log_eval_*.txt）
- PointRCNN: 找不到 log_path（）
- PointPillars: 找不到 log_path（）

> 若出现 `MISMATCH`，请先重新导出 tradeoff（`python scripts/plot_tradeoffs_from_runs.py`），再运行本脚本。

---

## 复现信息
- 图像来源目录：`/home/yaohui/OpenPCDet/reports/tradeoff_20251104-0220`
- CSV：`compare_points.csv`（同目录）
- 生成时间：2025-11-04T03:35:40
