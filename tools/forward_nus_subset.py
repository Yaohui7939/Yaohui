import argparse, os, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--data_path', default='/data/nuScenes')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--max_iter', type=int, default=32)
    args = ap.parse_args()

    logger = common_utils.create_logger()
    cfg_from_yaml_file(args.cfg_file, cfg)

    # === 关键补丁：强制 PointPillars 的 nz == 1（柱子模式） ===
    pc = cfg.DATA_CONFIG.POINT_CLOUD_RANGE  # [x_min, y_min, z_min, x_max, y_max, z_max]
    z_span = float(pc[5] - pc[2])
    for proc in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if proc.NAME == 'transform_points_to_voxels':
            vs = list(proc.VOXEL_SIZE)
            vs[2] = z_span      # 让 (z_max - z_min) / voxel_size_z == 1
            proc.VOXEL_SIZE = vs
            logger.info(f'[PATCH] VOXEL_SIZE -> {proc.VOXEL_SIZE}  (z_span={z_span})')
            break
    # ========================================================

    ds = NuScenesDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=Path(args.data_path),
        logger=logger
    )
    logger.info(f'[DATASET] len={len(ds)}')
    if len(ds) == 0:
        logger.error('Dataset empty'); return

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=0, pin_memory=False, collate_fn=ds.collate_batch)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    if args.ckpt and os.path.isfile(args.ckpt):
        model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
        logger.info(f'Loaded ckpt: {args.ckpt}')
    elif args.ckpt:
        logger.warning(f'--ckpt not found: {args.ckpt}  (use random init)')

    model.cuda().eval()

    seen = 0; t0 = time.time()
    with torch.no_grad():
        for it, batch_dict in enumerate(dl):
            if it >= args.max_iter: break
            load_data_to_gpu(batch_dict)
            pred_dicts, _ = model(batch_dict)
            num_boxes = sum(int(len(p.get('pred_boxes', []))) for p in pred_dicts)
            logger.info(f'[OK] forward batch {it+1}/{args.max_iter} | boxes={num_boxes}')
            seen += len(batch_dict['frame_id'])

    logger.info(f'[DONE] forward-only on {seen} frames in {time.time()-t0:.2f}s')

if __name__ == '__main__':
    main()
