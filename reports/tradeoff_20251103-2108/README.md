# Trade-off Curves — PointPillars vs PointRCNN
输出目录：/home/yaohui/OpenPCDet/reports/tradeoff_20251103-2108

生成文件：
- fig1_accuracy_latency_log.png
- fig2_recall_latency.png
- fig3_fps_precision_log.png
- points.csv（原始点）



> Precision≈TP/预测总数（基于日志中的 TP、Frames×AvgPred），IoU=0.3。  
> 建议用 **降低 K** 与 **提升 score** 联合调参，得到更高精度、更低延迟的折中曲线。
