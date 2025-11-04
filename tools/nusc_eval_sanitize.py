
import os, json, csv, math, argparse
from nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import NuScenesEval
from nuscenes.utils.splits import create_splits_scenes

def unit_quat(q):
    n = math.sqrt(sum(float(v)*float(v) for v in q))
    if not math.isfinite(n) or n < 1e-6:
        return None
    return [float(v)/n for v in q]

def collect_tokens(nusc: NuScenes, eval_set: str):
    from nuscenes.utils.splits import create_splits_scenes
    split_map = create_splits_scenes()
    if eval_set not in split_map:
        raise ValueError(f'Unknown eval_set {eval_set}')
    target_scene_names = set(split_map[eval_set])
    def tokens_of_scene(scene):
        toks=[]; tok=scene['first_sample_token']
        while tok:
            toks.append(tok)
            samp = nusc.get('sample', tok)
            tok  = samp['next']
        return toks
    toks = set()
    for sc in nusc.scene:
        if sc['name'] in target_scene_names:
            toks.update(tokens_of_scene(sc))
    return toks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res_in', required=True)
    ap.add_argument('--dataroot', default='/data/nuScenes')
    ap.add_argument('--version',  default='v1.0-trainval')
    ap.add_argument('--eval_set', default='val', choices=['train','val','mini_train','mini_val'])
    ap.add_argument('--out_dir',  default=None)
    ap.add_argument('--max_per_sample', type=int, default=500)
    ap.add_argument('--score_min', type=float, default=0.0)
    args = ap.parse_args()

    res_in  = os.path.abspath(args.res_in)
    out_dir = args.out_dir or os.path.join(os.path.dirname(res_in), 'nusc_eval_sanitized')
    res_out = res_in.replace('.json', '_sanitized.json')

    print('[INFO] dataroot =', args.dataroot)
    print('[INFO] version  =', args.version)
    print('[INFO] eval_set =', args.eval_set)
    print('[INFO] res_in   =', res_in)

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    cfg  = config_factory('detection_cvpr_2019')
    valid_names = set(cfg.class_names)

    target_tokens = collect_tokens(nusc, args.eval_set)
    print(f'[INFO] target sample_tokens: {len(target_tokens)}')

    P = json.load(open(res_in, 'r'))
    src = P.get('results', {})
    if not isinstance(src, dict):
        raise RuntimeError('results 字段不是字典')

    kept = dropped = 0
    cleaned = {}

    for tok in target_tokens:
        items = src.get(tok, [])
        if not isinstance(items, list):
            items = []

        # 排序+截断
        def _score(it):
            try:
                s = float(it.get('detection_score', 0.0))
            except:
                s = 0.0
            return s if math.isfinite(s) else 0.0

        items = sorted(items, key=_score, reverse=True)[:args.max_per_sample]

        out_items = []
        for it in items:
            try:
                name = it.get('detection_name', None)
                if name not in valid_names:
                    dropped += 1; 
                    continue

                trans = it.get('translation', None)
                size  = it.get('size', None)
                rot   = it.get('rotation', None)
                vel   = it.get('velocity', [0.0, 0.0])
                score = _score(it)
                attr  = it.get('attribute_name', '') or ''

                if score < args.score_min:
                    dropped += 1; 
                    continue

                if not (isinstance(trans, list) and len(trans)==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in trans)):
                    dropped += 1; continue
                if not (isinstance(size, list) and len(size)==3 and all(isinstance(v,(int,float)) and v>1e-3 and math.isfinite(v) for v in size)):
                    dropped += 1; continue
                if not (isinstance(rot, list) and len(rot)==4 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in rot)):
                    dropped += 1; continue
                rot_u = unit_quat(rot)
                if rot_u is None:
                    dropped += 1; 
                    continue
                if not (isinstance(vel, list) and len(vel)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in vel)):
                    vel = [0.0, 0.0]

                box = DetectionBox(
                    sample_token   = tok,
                    translation    = [float(v) for v in trans],
                    size           = [float(v) for v in size],
                    rotation       = [float(v) for v in rot_u],
                    velocity       = [float(vel[0]), float(vel[1])],
                    detection_name = name,
                    detection_score= float(score),
                    attribute_name = attr
                )
                out_items.append(box.serialize()); kept += 1
            except Exception:
                dropped += 1
                continue

        cleaned[tok] = out_items

    # 确保所有 token 都有列表（不是 None）
    for tok in target_tokens:
        if tok not in cleaned:
            cleaned[tok] = []

    json.dump(
        {
            'meta': {
                'use_camera': False, 'use_lidar': True, 'use_radar': False, 'use_map': False, 'use_external': False
            },
            'results': cleaned
        }, 
        open(res_out, 'w')
    )

    print(f'[OK] sanitized JSON -> {res_out}')
    print(f'[STATS] kept={kept}, dropped={dropped}, tokens={len(cleaned)}')

    os.makedirs(out_dir, exist_ok=True)
    NuScenesEval(nusc, cfg, res_out, args.eval_set, out_dir, verbose=True).main(render_curves=False)

    ms_path = os.path.join(out_dir, 'metrics_summary.json')
    if os.path.isfile(ms_path):
        ms = json.load(open(ms_path,'r'))
        csv_path = os.path.join(out_dir, 'metrics_summary.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['metric','value'])
            for k in ['mAP','NDS']:
                if k in ms: w.writerow([k, ms[k]])
            if 'label_aps' in ms:
                w.writerow([]); w.writerow(['class','AP'])
                for cls, ap in ms['label_aps'].items():
                    w.writerow([cls, ap])
        print('[OK] CSV:', csv_path)
    else:
        print('[WARN] metrics_summary.json not found at', ms_path)

    print('[DONE] outputs ->', out_dir)

if __name__ == '__main__':
    main()
