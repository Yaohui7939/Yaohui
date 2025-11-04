import os, json, math, argparse
from nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.evaluate import NuScenesEval
from nuscenes.utils.splits import create_splits_scenes

CLASSES = {
    'car','truck','construction_vehicle','bus','trailer',
    'barrier','motorcycle','bicycle','pedestrian','traffic_cone'
}

def unit_quat(q):
    n = math.sqrt(sum(float(x)*float(x) for x in q))
    return [q[0]/n, q[1]/n, q[2]/n, q[3]/n] if n > 1e-6 else [1.0, 0.0, 0.0, 0.0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res_in', required=True)
    ap.add_argument('--dataroot', default='/data/nuScenes')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--eval_set', default='val')
    ap.add_argument('--score_min', type=float, default=0.0)
    args = ap.parse_args()

    # 1) 收集 val split 的 sample_token（目标 6019）
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    split_scenes = set(create_splits_scenes()[args.eval_set])
    tgt_tokens = [s['token'] for s in nusc.sample
                  if nusc.get('scene', s['scene_token'])['name'] in split_scenes]

    # 2) 读取原始结果
    P = json.load(open(args.res_in, 'r'))
    R = P.get('results', {})

    # 3) 对齐并清洗（缺就填空列表，列表内严禁 None）
    out_res = {}
    for tok in tgt_tokens:
        lst = R.get(tok, [])
        if not isinstance(lst, list):
            lst = []
        clean = []
        for d in lst:
            if not isinstance(d, dict):
                continue
            tn = d.get('detection_name')
            tr = d.get('translation')
            sz = d.get('size')
            rot = d.get('rotation')
            sc = d.get('detection_score')
            # 基本校验
            if tn not in CLASSES or sc is None or sc < args.score_min:
                continue
            if not (isinstance(tr, list) and len(tr) == 3 and all(isinstance(x,(int,float)) for x in tr)):
                continue
            if not (isinstance(sz, list) and len(sz) == 3 and all(isinstance(x,(int,float)) and x > 0 for x in sz)):
                continue
            if not (isinstance(rot, list) and len(rot) == 4 and all(isinstance(x,(int,float)) for x in rot)):
                continue
            vel = d.get('velocity')
            if not (isinstance(vel, list) and len(vel) == 2 and all(isinstance(x,(int,float)) for x in vel)):
                d['velocity'] = [0.0, 0.0]
            d['rotation'] = unit_quat(d['rotation'])
            d['sample_token'] = tok
            clean.append(d)
        out_res[tok] = clean

    # 4) 写出 & 评测
    out = args.res_in.replace('.json', '_aligned_clean.json')
    json.dump({'meta': P.get('meta', {}), 'results': out_res}, open(out, 'w'))
    print('[WROTE]', out)

    cfg = config_factory('detection_cvpr_2019')
    out_dir = os.path.join(os.path.dirname(out), 'nusc_eval')
    NuScenesEval(nusc, cfg, out, args.eval_set, out_dir, verbose=True).main(render_curves=False)
    print('[DONE] eval ->', out_dir)

if __name__ == '__main__':
    main()
