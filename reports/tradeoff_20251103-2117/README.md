# Trade-off Curves — PointPillars vs PointRCNN
输出目录：/home/yaohui/OpenPCDet/reports/tradeoff_20251103-2117

生成文件：
- fig1_accuracy_latency_log.png
- fig2_recall_latency.png
- fig3_fps_precision_log.png
- points.csv（原始点）

> Precision≈TP/预测总数（基于日志中的 TP、Frames×AvgPred），IoU=0.3。
> 横轴对数是为了在低精度段也看得见差异。建议通过调高 score、减小 K（NMS_POST_MAXSIZE）联合调参，得到更高精度、更低延迟的折中。
