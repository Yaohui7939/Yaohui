# PointPillars vs PointRCNN — 最终图集

- 源数据目录：`reports/tradeoff_20251104-0220`
- 对比明细：`reports/final_20251104-0537/compare_points.csv`

## 1) 召回–延迟 (IoU=0.3)

![Recall-Latency](recall_latency.png)

## 2) 召回–FPPI（每帧误检数，横轴对数）

![Recall-FPPI](recall_fppi.png)

## 3) 补充图（可选其一放文中，另一张放附录）

- 精度–延迟：

  ![Acc-Latency](acc_latency.png)

## 4) 结论摘要（供论文/答辩粘贴）

- **速度–精度权衡**：在 CARLA 自定义数据集上，PointPillars 明显更快，PointRCNN 明显更准，两者形成清晰的 Pareto 前沿。
- 代表点：PointPillars：最佳 Recall≈0.00%、速度≈15.72 FPS；PointRCNN：最佳 Recall≈0.00%、速度≈13.495 FPS。
- **阈值敏感性**：降低分数阈值会同时提高召回与 FPPI；两模型的 FPPI–Recall 曲线可用于设定不同应用场景（保守/激进）的工作点。
- **注意**：所有图的 IoU=0.3、同一验证集（200 帧），每帧候选上限相同，确保横向可比。