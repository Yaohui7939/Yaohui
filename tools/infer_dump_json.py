
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, argparse, numpy as np, torch, logging
from pathlib import Path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network, load_data_to_gpu
from pcdet.datasets.dataset import DatasetTemplate  # 兼容你的版本

logger = logging.getLogger("infer_dump")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)

class SimpleDemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, root_path, ext='.bin'):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=False)
        self.root = Path(root_path)
        self.ext = ext
        self.files = sorted(self.root.glob(f'*{ext}'))
        assert len(self.files) > 0, f'No *{ext} under {self.root}'
    def __len__(self): return len(self.files)
    def __getitem__(self, idx):
        cur = self.files[idx]
        pts = np.fromfile(str(cur), dtype=np.float32)
        if pts.size % 4 == 0:
            pts = pts.reshape(-1, 4)  # x y z intensity
        elif pts.size % 3 == 0:
            pts = pts.reshape(-1, 3)  # x y z（若无强度）
        else:
            raise RuntimeError(f'Unexpected point array size in {cur}')
        data_dict = self.prepare_data({'points': pts, 'frame_id': cur.stem})
        return data_dict

def ensure_batch_dims(data_dict):
    import numpy as np, torch
    # points: 期望 [N, C]，其中第一列是 batch_idx（全 0）
    if 'points' in data_dict:
        pts = data_dict['points']
        if isinstance(pts, torch.Tensor):
            pts = pts.detach().cpu().numpy()
        pts = pts.astype(np.float32, copy=False)
        # 如果只有 3 列（xyz），补强度列；如果 4 列（xyz+i），保留
        if pts.shape[1] == 3:
            pts = np.concatenate([pts, np.zeros((pts.shape[0],1), dtype=np.float32)], axis=1)
        # 在最前面补 batch_idx 列（全 0）
        if pts.shape[1] in (4,5):  # 未含 batch_idx
            batch = np.zeros((pts.shape[0],1), dtype=np.float32)
            pts = np.concatenate([batch, pts], axis=1)
        data_dict['points'] = pts  # [N, 1+xyz+i(+...)]
    # voxel_coords: 期望 [M, 4]，列为 [batch, z, y, x]
    if 'voxel_coords' in data_dict:
        vc = data_dict['voxel_coords']
        if isinstance(vc, torch.Tensor):
            vc = vc.detach().cpu().numpy()
        vc = vc.astype(np.int32, copy=False)
        if vc.shape[1] == 3:
            batch = np.zeros((vc.shape[0],1), dtype=np.int32)
            vc = np.concatenate([batch, vc], axis=1)
        data_dict['voxel_coords'] = vc
    # 明确 batch_size
    data_dict['batch_size'] = 1
    return data_dict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--bin_dir', required=True)
    ap.add_argument('--out_json', required=True)
    ap.add_argument('--ext', default='.bin')
    ap.add_argument('--score_thresh', type=float, default=0.0)
    ap.add_argument('--pc_range', nargs=6, type=float, default=None,
                    help='x_min y_min z_min x_max y_max z_max（PointPillars 的 z 厚度必须=4m，如 -3 1）')
    args = ap.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    # 不强制改范围；确需改时保证 z 厚度=4m（否则 PointPillars 会触发 nz==1）
    if args.pc_range is not None:
        zmin, zmax = args.pc_range[2], args.pc_range[5]
        if abs((zmax - zmin) - 4.0) > 1e-6:
            raise ValueError(f'Invalid z thickness {zmax - zmin:.2f}. For PointPillars it must be exactly 4.0 (e.g., -3 1).')
        cfg.DATA_CONFIG.POINT_CLOUD_RANGE = args.pc_range

    dataset = SimpleDemoDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, args.bin_dir, args.ext)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=not torch.cuda.is_available())
    if torch.cuda.is_available():
        model.cuda()
    model.eval()

    all_preds = {}
    with torch.no_grad():
        for i in range(len(dataset)):
            data_dict = dataset[i]
            data_dict = ensure_batch_dims(data_dict)
            load_data_to_gpu(data_dict)  # 转 tensor 并搬到 GPU/CPU
            pred_dicts, _ = model(data_dict)

            frame_id = data_dict.get('frame_id', [''])[0] if isinstance(data_dict.get('frame_id'), list) else data_dict.get('frame_id', '')
            pd = pred_dicts[0]
            boxes  = pd.get('pred_boxes',  None)
            scores = pd.get('pred_scores', None)
            labels = pd.get('pred_labels', None)

            recs = []
            if boxes is not None:
                b = boxes.detach().cpu().numpy()
                s = scores.detach().cpu().numpy() if scores is not None else np.ones((b.shape[0],), dtype=np.float32)
                l = labels.detach().cpu().numpy() if labels is not None else np.zeros((b.shape[0],), dtype=np.int32)
                for bb, sc, lb in zip(b, s, l):
                    if sc < args.score_thresh:
                        continue
                    cx, cy, cz, dx, dy, dz, yaw = [float(x) for x in bb.tolist()]
                    idx = int(lb)
                    # 多数模型标签从 1 起
                    if 1 <= idx <= len(cfg.CLASS_NAMES):
                        name = cfg.CLASS_NAMES[idx - 1]
                    else:
                        name = str(idx)
                    recs.append({'name': name,'score': float(sc),
                                 'cx': cx,'cy': cy,'cz': cz,
                                 'l': dx,'w': dy,'h': dz,'yaw': yaw})
            all_preds[frame_id] = recs

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(all_preds))
    print('[WROTE]', args.out_json, f'({len(all_preds)} frames)')

if __name__ == '__main__':
    main()
