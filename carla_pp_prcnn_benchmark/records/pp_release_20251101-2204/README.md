# PointPillars (CARLA Custom3D) — Release

## 数据 & 配置
- 训练/验证帧数：train=1,800，val=200  
- 感知范围：x∈[0,70.4]m, y∈[-40,40]m, z∈[-3,1]m  
- 类别：Car, Pedestrian  
- Anchor（已对齐数据中值）：  
  - Car: [w=4.331, l=1.992, h=1.662]  
  - Ped: [w=0.376, l=0.376, h=1.86]  
- 主配置：`carla_custom_pointpillars.yaml`  
- 权重：`ckpt_epoch60.pth`

## 推理与评测（可复现）
1) 离线预测 dump（已完成，位于 `dump_val_inrange/`）  
2) 旋转 IoU（BEV）评测（in-range & yaw 修正后）  
   - Car @ IoU=0.3: **AP≈0.607**, P_end≈0.646, R_end≈0.662  
   - Car @ IoU=0.5: **AP≈0.132**, P_end≈0.151, R_end≈0.155  
   - Ped @ IoU=0.25: **AP≈1.000**, P_end≈0.980, R_end≈1.000  
   > 说明：Ped AP 偏“满分”，可能与当前样本密度/阈值有关，后续建议做类别独立阈值或再训校准。

## 可视化
- 示例 BEV 见 `viz_bev/`（带类别图例、坐标单位 m）。

## 备注
- 评测采用 in-range 过滤（与感知范围一致），yaw 单位/符号已自动归一化。
- 后处理默认：score_th=0.3（可在 `viz_bev_from_dump.py` 调整试验）。
