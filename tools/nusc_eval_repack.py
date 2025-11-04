import os, json, math, argparse
from nuscenes import NuScenes
from nuscenes.eval.detection.config import config_factory
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import NuScenesEval
from nuscenes.utils.splits import create_splits_scenes

ALLOW = {
    'car','truck','construction_vehicle','bus','trailer',
    'barrier','motorcycle','bicycle','pedestrian','traffic_cone'
}

def unit_quat(q):
    # q: [w, x, y, z]
    n = math.sqrt(sum(float(x)*float(x) for x in q)) if q else 0.0
    if n <= 1e-6:
        return [1.0, 0.0, 0.0, 0.0]
    return [float(q[0])/n, float(q[1])/n, float(q[2])/n, float(q[3])/n]

def to_det_box(d: dict, tok: str) -> DetectionBox | None:
    """
    将原 JSON 的一个检测框字典安全地转为 DetectionBox；
    任何缺字段/类型不合法的条目一律丢弃，确保不会产生 None。
    """
    if not isinstance(d, dict):
        return None
    name = d.get('detection_name')
    if name not in ALLOW:
        return None

    score = d.get('detection_score', 0.0)
    try:
        score = float(score)
    except Exception:
        return None

    tr = d.get('translation')
    if not (isinstance(tr, list) and len(tr) == 3 and all(isinstance(x,(int,float)) for x in tr)):
        return None
    tr = [float(x) for x in tr]

    sz = d.get('size')
    if not (isinstance(sz, list) and len(sz) == 3 and all(isinstance(x,(int,float)) and x > 0 for x in sz)):
        return None
    sz = [float(x) for x in sz]

    rot = d.get('rotation')
    if not (isinstance(rot, list) and len(rot) == 4 and all(isinstance(x,(int,float)) for x in rot)):
        return None
    rot = unit_quat(rot)

    vel = d.get('velocity')
    if not (isinstance(vel, list) and len(vel) == 2 and all(isinstance(x,(int,float)) for x in vel)):
        vel = [0.0, 0.0]
    vel = [float(vel[0]), float(vel[1])]

    # attribute_name 可留空字符串；devkit能接受
    attr = d.get('attribute_name', '')

    try:
        return DetectionBox(
            sample_token = tok,
            translation  = tr,
            size         = sz,
            rotation     = rot,
            velocity     = vel,
            detection_name  = name,
            detection_score = float(score),
            attribute_name  = attr
        )
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res_in', required=True, help='path to results_nusc.json')
    ap.add_argument('--dataroot', default='/data/nuScenes')
    ap.add_argument('--version',  default='v1.0-trainval')
    ap.add_argument('--eval_set', default='val')
    ap.add_argument('--score_min', type=float, default=0.0)
    args = ap.parse_args()

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    split_scenes = set(create_splits_scenes()[args.eval_set])
    tgt_tokens = [s['token'] for s in nusc.sample
                  if nusc.get('scene', s['scene_token'])['name'] in split_scenes]

    P = json.load(open(args.res_in, 'r'))
    raw_results = P.get('results', {})

    # 统计
    orig_tokens = set(raw_results.keys())
    orig_boxes = sum(len(v) for v in raw_results.values() if isinstance(v, list))

    # 重打包 -> DetectionBox 序列化结果
    out_results = {}
    kept_boxes = 0
    dropped_boxes = 0

    for tok in tgt_tokens:
        lst = raw_results.get(tok, [])
        if not isinstance(lst, list):
            lst = []
        clean_boxes = []
        for d in lst:
            # score 阈值过滤
            sc = d.get('detection_score', 0.0) if isinstance(d, dict) else 0.0
            try:
                sc = float(sc)
            except Exception:
                sc = -1.0
            if sc < args.score_min:
                dropped_boxes += 1
                continue
            box = to_det_box(d, tok)
            if box is None:
                dropped_boxes += 1
                continue
            clean_boxes.append(box.serialize())
            kept_boxes += 1
        out_results[tok] = clean_boxes  # 没有预测时是空列表 []

    meta = P.get('meta', None)
    if not isinstance(meta, dict):
        meta = {
            "use_camera": False,
            "use_lidar":  True,
            "use_radar":  False,
            "use_map":    False,
            "use_external": False
        }

    out_path = args.res_in.replace('.json', '_repacked.json')
    json.dump({"meta": meta, "results": out_results}, open(out_path, 'w'))
    print(f"[INFO] tokens: target={len(tgt_tokens)} | in_orig={len(orig_tokens)}")
    print(f"[INFO] boxes : orig={orig_boxes} | kept={kept_boxes} | dropped={dropped_boxes}")
    print("[WROTE]", out_path)

    cfg = config_factory('detection_cvpr_2019')
    out_dir = os.path.join(os.path.dirname(out_path), 'nusc_eval_repacked')
    NuScenesEval(nusc, cfg, out_path, args.eval_set, out_dir, verbose=True).main(render_curves=False)
    print('[DONE] eval ->', out_dir)

if __name__ == '__main__':
    main()
