#!/usr/bin/env python
"""
Make adverse/clear subsets for nuScenes based on scene descriptions.
It reads v1.0-trainval JSON (scene.json/log.json) to build scene descriptions,
then splits infos_{train,val}.pkl into *_adverse.pkl and *_clear.pkl.

Adverse keywords (case-insensitive): night, dusk, dawn, rain, rainy, fog, overcast, snow.
You can customize via --adverse "rain,night".
"""
import argparse, os, pickle, re, json

def load_infos(path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "infos" in obj:
        return obj, obj["infos"], True
    return obj, obj, False

def save_infos(container, infos, is_dict, out_path):
    if is_dict:
        container["infos"] = infos
        obj = container
    else:
        obj = infos
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[✓] wrote {out_path} with {len(infos)} samples")

def build_scene_desc_map(dataroot: str):
    sj = os.path.join(dataroot, "v1.0-trainval", "scene.json")
    lj = os.path.join(dataroot, "v1.0-trainval", "log.json")
    with open(sj, "r") as f:
        scenes = json.load(f)
    with open(lj, "r") as f:
        logs = {x["token"]: x for x in json.load(f)}
    desc = {}
    for s in scenes:
        log = logs.get(s.get("log_token",""), {})
        text = " ".join([str(s.get("description","")), str(log.get("location","")), str(log.get("vehicle","")), str(log.get("logfile",""))])
        desc[s.get("name","")] = text.lower()
    return desc

def guess_scene_name_from_info(info):
    # Try common fields; fallback parse from lidar_path like "samples/LIDAR_TOP/scene-XXXX/..."
    for k in ["scene_name", "scene", "scene_id"]:
        if k in info and isinstance(info[k], str) and info[k].startswith("scene-"):
            return info[k]
    lp = info.get("lidar_path") or (info.get("lidar_points",{}) or {}).get("lidar_path")
    if isinstance(lp, str) and "scene-" in lp:
        s = lp.split("scene-")[-1].split("/")[0]
        return f"scene-{s}"
    return None

def split_by_adverse(infos, scene_desc, adverse_words):
    rx = re.compile("|".join([re.escape(w.lower()) for w in adverse_words]))
    adv, clr, miss = [], [], 0
    for it in infos:
        sn = guess_scene_name_from_info(it)
        if not sn:
            miss += 1; clr.append(it); continue
        d = scene_desc.get(sn, "")
        (adv if rx.search(d) else clr).append(it)
    print(f"[i] scene matched: adverse={len(adv)}, clear={len(clr)}, unknown_scene={miss}")
    return adv, clr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--train_infos", required=True)
    ap.add_argument("--val_infos", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--adverse", default="night,dusk,dawn,rain,rainy,fog,overcast,snow")
    args = ap.parse_args()

    adverse_words = [w.strip().lower() for w in args.adverse.split(",") if w.strip()]
    sdmap = build_scene_desc_map(args.dataroot)

    # Train split
    t_cont, t_infos, t_is_dict = load_infos(args.train_infos)
    adv, clr = split_by_adverse(t_infos, sdmap, adverse_words)
    save_infos(t_cont, adv, t_is_dict, os.path.join(args.out_dir, "infos_train_adverse.pkl"))
    save_infos(t_cont, clr, t_is_dict, os.path.join(args.out_dir, "infos_train_clear.pkl"))

    # Val split
    v_cont, v_infos, v_is_dict = load_infos(args.val_infos)
    adv, clr = split_by_adverse(v_infos, sdmap, adverse_words)
    save_infos(v_cont, adv, v_is_dict, os.path.join(args.out_dir, "infos_val_adverse.pkl"))
    save_infos(v_cont, clr, v_is_dict, os.path.join(args.out_dir, "infos_val_clear.pkl"))

if __name__ == "__main__":
    main()
