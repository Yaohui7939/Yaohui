import os, glob, pickle, yaml
from pathlib import Path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
from pcdet.utils import common_utils

repo = Path.cwd()
model_cfg = repo/'cfgs/nuscenes_models/cbgs_pp_multihead_local.yaml'
dataroot = '/data/nuScenes'

def count_infos(pkl):
    with open(pkl,'rb') as f:
        D = pickle.load(f)
    if isinstance(D, dict) and 'infos' in D: return len(D['infos'])
    if isinstance(D, list): return len(D)
    return 0

# 找 dataset base 配置
M = yaml.safe_load(open(model_cfg))
base_rel = M['DATA_CONFIG']['_BASE_CONFIG_']
base_cfg = (repo/base_rel) if str(base_rel).startswith('cfgs/') else (model_cfg.parent/base_rel)
base_cfg = base_cfg.resolve()
print('[BASE CFG]', base_cfg)

Dset = yaml.safe_load(open(base_cfg)) or {}
Dset.setdefault('DATA_PATH', dataroot)
Dset.setdefault('VERSION', 'v1.0-trainval')
Dset.setdefault('DATA_SPLIT', {'train':'train','test':'val'})
Dset.setdefault('INFO_PATH', {'train':['nuscenes_infos_10sweeps_train.pkl'],
                              'test':['nuscenes_infos_10sweeps_val.pkl'],
                              'val':['nuscenes_infos_10sweeps_val.pkl']})

# 当前 test pkl 情况
cur_test = Dset['INFO_PATH']['test'][0]
print('[CURRENT TEST]', cur_test, '| exists=', os.path.isfile(cur_test))
cur_len = count_infos(cur_test) if os.path.isfile(cur_test) else -1
print('[CURRENT TEST LEN]', cur_len)

# 找到仓库里最大的 val pkl（通常是完整的 487MB 那个）
cands = sorted(glob.glob('data/nuscenes/**/nuscenes_infos*val*.pkl', recursive=True), key=lambda p: os.path.getsize(p) if os.path.isfile(p) else 0, reverse=True)
base_val = cands[0] if cands else None
if not base_val or not os.path.isfile(base_val):
    # 兜底：看看 /data/nuScenes 下面有没有
    alt = '/data/nuScenes/v1.0-trainval/nuscenes_infos_10sweeps_val.pkl'
    if os.path.isfile(alt): base_val = alt
assert base_val and os.path.isfile(base_val), 'No val pkl found under data/nuscenes/** or /data/nuScenes/v1.0-trainval/'
print('[BASE VAL PKL]', base_val, '| size=%.1f MB' % (os.path.getsize(base_val)/1024/1024))

# 过滤出本机真实存在的样本（含 sweeps）
with open(base_val,'rb') as f:
    D = pickle.load(f)
infos = D['infos'] if isinstance(D, dict) and 'infos' in D else (D if isinstance(D, list) else [])
keep=[]
for it in infos:
    lp = it.get('lidar_path') or it.get('lidar_file') or it.get('lidar_points',{}).get('lidar_path')
    if not lp or not os.path.isfile(os.path.join(dataroot, lp)): 
        continue
    sweeps=[]
    for s in it.get('sweeps',[]):
        sp = s.get('lidar_path') or s.get('lidar_file')
        if sp and os.path.isfile(os.path.join(dataroot, sp)):
            sweeps.append(s)
    it = dict(it); it['sweeps']=sweeps
    keep.append(it)

out_pkl = (repo/'data/nuscenes/v1.0-trainval/nuscenes_infos_val_available.pkl').resolve()
out_pkl.parent.mkdir(parents=True, exist_ok=True)
with open(out_pkl,'wb') as f:
    pickle.dump({'infos': keep, 'metadata': (D.get('metadata',{}) if isinstance(D, dict) else {})}, f)
print('[BUILT]', out_pkl, '| len=', len(keep))

# 改 dataset 配置：val/test 都用上面的绝对路径；test split=val
Dset['INFO_PATH']['val']  = [str(out_pkl)]
Dset['INFO_PATH']['test'] = [str(out_pkl)]
Dset['DATA_SPLIT']['test'] = 'val'
with open(base_cfg,'w') as f: yaml.safe_dump(Dset, f, sort_keys=False)
print('[PATCHED]', base_cfg)
print('  DATA_PATH       =', Dset['DATA_PATH'])
print('  DATA_SPLIT.test =', Dset['DATA_SPLIT']['test'])
print('  INFO_PATH.val   =', Dset['INFO_PATH']['val'])
print('  INFO_PATH.test  =', Dset['INFO_PATH']['test'])

# 再实例化看最终长度
cfg_from_yaml_file(str(model_cfg), cfg)
logger = common_utils.create_logger()
ds = NuScenesDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                     training=False, root_path=Path(dataroot), logger=logger)
infos2 = getattr(ds,'infos', getattr(ds,'nusc_infos', []))
print('[FINAL LEN]', len(infos2))
