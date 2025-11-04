import argparse, json, os, pickle
from pathlib import Path
import numpy as np

def in_range_xy(boxes, xr, yr):
    if len(boxes)==0: return np.zeros((0,), dtype=bool)
    xs, ys = boxes[:,0], boxes[:,1]
    return (xs>=xr[0])&(xs<=xr[1])&(ys>=yr[0])&(ys<=yr[1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump_dir', required=True, help='原始预测 dump 目录（含 preds.jsonl 与 frames/）')
    ap.add_argument('--infos_pkl', required=True, help='原始 infos_val.pkl')
    ap.add_argument('--out_dump_dir', required=True, help='输出过滤后的 dump 目录')
    ap.add_argument('--out_infos_pkl', required=True, help='输出过滤后的 infos_val_inrange.pkl')
    ap.add_argument('--score_th', type=float, default=0.2)
    ap.add_argument('--xrange', type=float, nargs=2, default=[0.0, 70.4])
    ap.add_argument('--yrange', type=float, nargs=2, default=[-40.0, 40.0])
    args = ap.parse_args()

    in_dump = Path(args.dump_dir)
    out_dump = Path(args.out_dump_dir)
    out_dump.mkdir(parents=True, exist_ok=True)
    (out_dump/'frames').mkdir(exist_ok=True)

    # 1) 过滤 infos（GT）
    infos = pickle.load(open(args.infos_pkl,'rb'))
    gt_tot_before = 0; gt_tot_after = 0
    for info in infos:
        ann = info.get('annos', {})
        boxes = np.asarray(ann.get('gt_boxes_lidar', ann.get('gt_boxes', [])))
        names = np.asarray(ann.get('name', []))
        gt_tot_before += len(boxes)
        m = in_range_xy(boxes, args.xrange, args.yrange)
        boxes = boxes[m]; names = names[m] if len(names)==len(m) else names
        ann['gt_boxes_lidar'] = boxes
        ann['name'] = names.tolist() if isinstance(names, np.ndarray) else names
        gt_tot_after += len(boxes)
    pickle.dump(infos, open(args.out_infos_pkl,'wb'))
    print(f"[infos] GT: {gt_tot_before} -> {gt_tot_after} (in-range)")

    # 2) 过滤 preds.jsonl（预测）
    pred_in = in_dump/'preds.jsonl'
    pred_out = out_dump/'preds.jsonl'
    n_frames=0; n_pred_bef=0; n_pred_aft=0
    with open(pred_in,'r') as fi, open(pred_out,'w') as fo:
        for line in fi:
            rec = json.loads(line)
            boxes = np.asarray(rec.get('boxes_lidar', []), dtype=float)
            scores = np.asarray(rec.get('scores', []), dtype=float)
            labels = np.asarray(rec.get('labels', []), dtype=int)
            n_pred_bef += len(boxes)

            keep = (scores >= args.score_th)
            keep &= in_range_xy(boxes, args.xrange, args.yrange)

            boxes = boxes[keep]; scores = scores[keep]; labels = labels[keep]
            n_pred_aft += len(boxes)

            out_rec = {
                'frame_id': rec.get('frame_id'),
                'boxes_lidar': boxes.tolist(),
                'scores': scores.tolist(),
                'labels': labels.tolist()
            }
            fo.write(json.dumps(out_rec)+'\n')
            n_frames += 1
    print(f"[preds] frames={n_frames}, preds: {n_pred_bef} -> {n_pred_aft} (score>={args.score_th} 且 in-range)")

    # 3)（可选）同步生成精简后的 per-frame JSON
    frames_in = in_dump/'frames'
    if frames_in.exists():
        for fn in sorted(frames_in.iterdir()):
            if not fn.name.endswith('.json'): continue
            rec = json.loads(fn.read_text())
            boxes = np.asarray(rec.get('boxes_lidar', []), dtype=float)
            scores = np.asarray(rec.get('scores', []), dtype=float)
            labels = np.asarray(rec.get('labels', []), dtype=int)

            keep = (scores >= args.score_th)
            keep &= in_range_xy(boxes, args.xrange, args.yrange)
            rec['boxes_lidar'] = boxes[keep].tolist()
            rec['scores'] = scores[keep].tolist()
            rec['labels'] = labels[keep].tolist()

            (out_dump/'frames'/fn.name).write_text(json.dumps(rec))
    print(f"[ok] Wrote filtered dump to: {out_dump}")
    print(f"[ok] Wrote filtered infos to: {args.out_infos_pkl}")

if __name__ == '__main__':
    main()
