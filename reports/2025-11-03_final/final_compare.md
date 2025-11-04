# PointRCNN vs PointPillars — CARLA 自定义数据集

固定阈值：score=0.05, NMS=0.7；同一验证集与感知范围（x∈[0,70.4], y∈[-40,40], z∈[-3,1]）。

| 模型 | Frames | Recall@0.3 | Recall@0.5 | Recall@0.7 | 每帧检测数 | 总检测数 | Car | Ped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PointRCNN (PointNet++) | 200 | 0.420714 | 0.022143 | 0.000000 | 300.000 | 60000 | 59768 | 232 |
| PointPillars (60e) | 200 | 0.032143 | 0.000000 | 0.000000 | 300.000 | 60000 | 56828 | 3172 |

- PRCNN日志: /home/yaohui/OpenPCDet/output/training/cfgs/carla_custom_pointrcnn_smoke/cmp_prcnn_s0.05_n0.7/eval/epoch_2/val/default/log_eval_20251103-164737.txt
- Pillars日志: /home/yaohui/OpenPCDet/output/training/cfgs/carla_custom_pointpillars/cmp_pillars_s0.05_n0.7/eval/epoch_60/val/default/log_eval_20251103-180600.txt
