from _bev_geom import obb_bev_iou
import math
# 完全重合 → 1
print("IoU same box:", obb_bev_iou(0,0,4,2,0, 0,0,4,2,0))
# 平移 1m（仍有较大交集）→ >0
print("IoU shifted 1m:", obb_bev_iou(0,0,4,2,0, 1,0,4,2,0))
# 旋转 30 度 → >0
print("IoU rot 30deg:", obb_bev_iou(0,0,4,2,0, 0,0,4,2,math.radians(30)))
