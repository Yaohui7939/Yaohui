#!/usr/bin/env python3
import yaml, pathlib, sys

repo = pathlib.Path(__file__).resolve().parents[2]  # ~/OpenPCDet
yaml_path = repo / "carla_pp_prcnn_benchmark" / "training" / "cfgs" / "carla_custom_pointrcnn.yaml"

if not yaml_path.exists():
    print(f"[!!] YAML not found: {yaml_path}")
    sys.exit(1)

cfg = yaml.safe_load(yaml_path.read_text())

# 1) ROI_HEAD.USE_BN = False
roi = cfg.setdefault('MODEL', {}).setdefault('ROI_HEAD', {})
roi['USE_BN'] = False

# 2) POST_PROCESSING.NMS_CONFIG
pp = cfg['MODEL'].setdefault('POST_PROCESSING', {})
pp.setdefault('NMS_CONFIG', {
    'MULTI_CLASSES_NMS': False,
    'NMS_TYPE': 'nms_gpu',
    'NMS_THRESH': 0.01,
    'NMS_PRE_MAXSIZE': 4096,
    'NMS_POST_MAXSIZE': 500
})

# 3) Batch size
opt = cfg.setdefault('OPTIMIZATION', {})
opt['BATCH_SIZE_PER_DEVICE'] = int(opt.get('BATCH_SIZE_PER_DEVICE', 1))

yaml_path.write_text(yaml.dump(cfg, sort_keys=False))
print("[ok] Patched:", yaml_path)
print("     ROI_HEAD.USE_BN=False")
print("     POST_PROCESSING.NMS_CONFIG ensured")
print("     OPTIMIZATION.BATCH_SIZE_PER_DEVICE =", opt['BATCH_SIZE_PER_DEVICE'])
