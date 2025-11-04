# Compare: PointPillars vs PointRCNN

- 输出目录：`/home/yaohui/OpenPCDet/reports/compare_20251103-1856`
## 指标（IoU=0.3，score=0.05, NMS=0.7）
- PointPillars: latency=0.0763s, recall=3.21%, accuracy≈precision=N/A, TP=None, GT=None, det_total=60000
- PointRCNN  : latency=16.5290s, recall=42.07%, accuracy≈precision=N/A, TP=None, GT=None, det_total=60000

> 说明：这里把“准确度”用 Precision@IoU=0.3 近似（TP/预测总数）。你当前两边都保留每帧最多 300 个候选（det_total≈帧数×300），因此 Precision 会较低；如果后处理阈值提高、或按每类/每帧做更严格过滤，Precision 会显著上升。