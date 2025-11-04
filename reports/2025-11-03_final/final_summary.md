# Final Summary (2025-11-03)

**目的**：产出可收尾、可复现实验的固定阈值评测与指标表。

## 选型结果
- 选择方式：by_heuristic
- 最佳组合：`grid_s0.05_n0.70`
- SCORE_THRESH=0.05, NMS_THRESH=0.7

## 关键指标（来自 sweep 与固定评测）
- frames=40, det/frame=67.375, total_det=2695
- recall@0.5=0.025
- recall@0.3=0.2875
- 固定评测目录：`/home/yaohui/OpenPCDet/output/training/cfgs/carla_custom_pointrcnn_smoke/final_grid_s0.05_n0.70`

## 复现实验关键信息
- CFG: `carla_pp_prcnn_benchmark/training/cfgs/carla_custom_pointrcnn_smoke.yaml`
- CKPT: `output/training/cfgs/carla_custom_pointrcnn_smoke/carla_prcnn_dbg/ckpt/checkpoint_epoch_2.pth`
- INFO(train): ['infos_train_mini.pkl']
- INFO(test): ['infos_val_mini.pkl']

## 备注
- 若 `grid_s0.60_*` 等组合出现“有召回但输出为 0”，属于阈值过严，已在筛选阶段剔除。
- 若需要把最佳阈值写回 YAML 作为默认推理值，可后续加一个 patch 脚本（我可以提供）。
