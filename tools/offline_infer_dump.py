import argparse, json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import numpy as np

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.utils import common_utils
from pcdet.datasets import build_dataset
from pcdet.models import build_network

def load_ckpt(model, ckpt_path, logger):
    logger.info(f"==> Loading parameters from checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state'], strict=False)
    logger.info("==> Done")

def to_device(batch_dict, device):
    import numpy as np
    def numpy_to_tensor(arr):
        # 仅数值/布尔类型转 Tensor，其它（例如字符串）原样返回
        if np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_:
            t = torch.from_numpy(arr)
            return t.float() if t.dtype.is_floating_point else t
        return arr

    for k, v in list(batch_dict.items()):
        if isinstance(v, torch.Tensor):
            batch_dict[k] = v.to(device, non_blocking=True)
        elif isinstance(v, np.ndarray):
            nv = numpy_to_tensor(v)
            if isinstance(nv, torch.Tensor):
                batch_dict[k] = nv.to(device, non_blocking=True)
            else:
                # 非数值 numpy（如字符串）转成 Python 列表，留在 CPU
                batch_dict[k] = nv.tolist()
        elif isinstance(v, list):
            new_list = []
            for x in v:
                if isinstance(x, torch.Tensor):
                    new_list.append(x.to(device, non_blocking=True))
                elif isinstance(x, np.ndarray):
                    nx = numpy_to_tensor(x)
                    if isinstance(nx, torch.Tensor):
                        new_list.append(nx.to(device, non_blocking=True))
                    else:
                        new_list.append(nx.tolist())
                else:
                    new_list.append(x)
            batch_dict[k] = new_list
    return batch_dict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg_file', required=True, type=str)
    ap.add_argument('--ckpt', required=True, type=str)
    ap.add_argument('--batch_size', default=8, type=int)
    ap.add_argument('--workers', default=4, type=int)
    ap.add_argument('--out_dir', required=True, type=str,
                   help='目录：写 preds.jsonl，以及可选的每帧 JSON')
    ap.add_argument('--per_frame_json', action='store_true')
    args = ap.parse_args()

    # cfg
    cfg_from_yaml_file(args.cfg_file, cfg)
    logger = common_utils.create_logger()
    logger.info(f"cfg_file: {args.cfg_file}")
    logger.info(f"classes: {cfg.CLASS_NAMES}")

    # dataset (test split)
    test_set = build_dataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False
    )
    test_loader = DataLoader(
        dataset=test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=test_set.collate_batch
    )

    # model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_network(cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.to(device).eval()
    load_ckpt(model, args.ckpt, logger)

    # outputs
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "preds.jsonl"
    frames_dir = out_dir / "frames"
    if args.per_frame_json:
        frames_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    with torch.no_grad(), open(jsonl_path, "w", encoding="utf-8") as fw:
        for batch_dict in test_loader:
            frame_ids = batch_dict.get('frame_id', None)
            # move tensors only
            batch_on_dev = to_device(batch_dict, device)
            pred_dicts, _ = model(batch_on_dev)

            for i, pred in enumerate(pred_dicts):
                # frame_id 优先来自 batch_dict['frame_id']
                if isinstance(frame_ids, (list, tuple)) and i < len(frame_ids):
                    fid = str(frame_ids[i])
                else:
                    fid = str(total)

                boxes = pred.get('pred_boxes', None)
                scores = pred.get('pred_scores', None)
                labels = pred.get('pred_labels', None)

                rec = {
                    "frame_id": fid,
                    "boxes_lidar": (boxes.detach().cpu().tolist() if isinstance(boxes, torch.Tensor) else []),
                    "scores": (scores.detach().cpu().tolist() if isinstance(scores, torch.Tensor) else []),
                    "labels": (labels.int().detach().cpu().tolist() if isinstance(labels, torch.Tensor) else []),
                }
                fw.write(json.dumps(rec) + "\n")
                if args.per_frame_json:
                    with open(frames_dir / f"{fid}.json", "w", encoding="utf-8") as f2:
                        json.dump(rec, f2)

                total += 1

    logger.info(f"Done. Frames written: {total}")
    logger.info(f"JSONL: {jsonl_path}")
    if args.per_frame_json:
        logger.info(f"Per-frame JSONs: {frames_dir}")

if __name__ == "__main__":
    main()
