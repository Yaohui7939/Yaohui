import json, re
from pathlib import Path
import argparse

def load_json(p):
    with open(p, 'r') as f:
        return json.load(f)

def main(nusc_root, out_scene='rainy_scene_tokens.txt', out_sample='rainy_sample_tokens.txt', out_files='keep_files.txt'):
    root = Path(nusc_root)
    meta_dir = root/'v1.0-trainval'

    scene = load_json(meta_dir/'scene.json')
    log = load_json(meta_dir/'log.json')
    sample = load_json(meta_dir/'sample.json')
    sd = load_json(meta_dir/'sample_data.json')
    cs = load_json(meta_dir/'calibrated_sensor.json')
    sensor = load_json(meta_dir/'sensor.json')

    # 建立映射：calibrated_sensor_token -> sensor.channel
    sensor_by_token = {s['token']: s for s in sensor}
    chan_by_cs = {}
    for c in cs:
        st = c['sensor_token']
        ch = sensor_by_token.get(st, {}).get('channel', '') or ''
        chan_by_cs[c['token']] = ch

    # 识别雨天 scene
    log_by_token = {x['token']: x for x in log}
    pat = re.compile(r'\brain|rainy|raining|wet\b', re.I)
    rainy_scene_tokens = []
    for sc in scene:
        desc = sc.get('description') or ''
        weather = (log_by_token.get(sc['log_token'], {}).get('weather') or '').lower()
        is_rain = ('rain' in weather) if weather else bool(pat.search(desc))
        if is_rain:
            rainy_scene_tokens.append(sc['token'])

    # scene -> samples
    samples_by_scene = {}
    for s in sample:
        samples_by_scene.setdefault(s['scene_token'], []).append(s['token'])
    rainy_sample_tokens = []
    for st in rainy_scene_tokens:
        rainy_sample_tokens.extend(samples_by_scene.get(st, []))
    rainy_sample_set = set(rainy_sample_tokens)

    # 通过 calibrated_sensor 还原 channel，再筛 LIDAR*
    keep_files = set()
    cnt_all_lidar = 0
    cnt_match = 0
    for sdi in sd:
        ch = sdi.get('channel') or chan_by_cs.get(sdi.get('calibrated_sensor_token',''), '')
        if ch.startswith('LIDAR'):
            cnt_all_lidar += 1
            if sdi.get('sample_token') in rainy_sample_set:
                fn = sdi.get('filename')
                if fn:
                    keep_files.add(fn)
                    cnt_match += 1

    Path(out_scene).write_text('\n'.join(rainy_scene_tokens))
    Path(out_sample).write_text('\n'.join(rainy_sample_tokens))
    Path(out_files).write_text('\n'.join(sorted(keep_files)))
    print(f'[OK] rainy scenes: {len(rainy_scene_tokens)}, rainy samples: {len(rainy_sample_tokens)}, keep files: {len(keep_files)}')
    print(f'[DBG] lidar-like entries: {cnt_all_lidar}, matched: {cnt_match}')
    print(f'written: {out_scene}, {out_sample}, {out_files}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nusc_root', required=True)
    ap.add_argument('--out_scene', default='rainy_scene_tokens.txt')
    ap.add_argument('--out_sample', default='rainy_sample_tokens.txt')
    ap.add_argument('--out_files', default='keep_files.txt')
    args = ap.parse_args()
    main(args.nusc_root, args.out_scene, args.out_sample, args.out_files)
