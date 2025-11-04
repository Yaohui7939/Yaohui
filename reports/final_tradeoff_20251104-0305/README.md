# Final Trade-off Report

- Generated at: 20251104-0305

- Source logs: cmp_* under output/training/... for PointPillars & PointRCNN


## Recommended operating points (per model)

- **PointPillars** @ s=0.05 : Recall@0.3=3.07%, Latency=0.07s, FPS=13.986/s, FPPI=199.98
- **PointRCNN** @ s=0.3 : Recall@0.3=41.00%, Latency=0.07s, FPS=13.495/s, FPPI=49.40

## Files

- CSV: `reports/final_tradeoff_20251104-0305/compare_points.csv`
- FIG: `reports/final_tradeoff_20251104-0305/recall_latency.png` (主图)
- FIG: `reports/final_tradeoff_20251104-0305/recall_fppi.png`
- FIG: `reports/final_tradeoff_20251104-0305/score_sweep_recall_fppi.png`
