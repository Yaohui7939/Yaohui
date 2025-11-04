import sys
# 先加载补丁，后导入原 train 入口
import pcdet.patches.roi_head_cls_fix  # noqa: F401  (side-effect: monkey patch)
from tools.train import main

if __name__ == "__main__":
    main()
