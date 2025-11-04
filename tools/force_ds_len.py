from pathlib import Path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
from pcdet.utils import common_utils

model_cfg = 'cfgs/nuscenes_models/cbgs_pp_smoke.yaml'
root = Path('/data/nuScenes')

cfg_from_yaml_file(model_cfg, cfg)
print('[CHECK] INFO_PATH.val =', cfg.DATA_CONFIG.INFO_PATH.get('val'))
print('[CHECK] INFO_PATH.test=', cfg.DATA_CONFIG.INFO_PATH.get('test'))
print('[CHECK] DATA_SPLIT    =', cfg.DATA_CONFIG.DATA_SPLIT)

logger = common_utils.create_logger()
ds = NuScenesDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                     training=False, root_path=root, logger=logger)
infos = getattr(ds,'infos', getattr(ds,'nusc_infos', []))
print('[LEN]', len(infos))
# 顺便看前3个文件实际是否存在
for i, it in enumerate(infos[:3]):
    lp = it.get('lidar_path') or it.get('lidar_file') or it.get('lidar_points',{}).get('lidar_path')
    p = root / (lp or '')
    print(f'[{i}]', lp, '-> exists=', p.is_file())
