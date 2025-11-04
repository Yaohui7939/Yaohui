
import os, json, glob
import numpy as np

CLASSES = ["Car", "Pedestrian"]

def save_bin_xyzit(filepath, points):
    points.astype(np.float32).tofile(filepath)

def write_meta_line(f, rec):
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def map_actor_to_class(actor_type_id: str):
    # CARLA blueprint id examples:
    # vehicle.tesla.model3 -> Car
    # walker.pedestrian.*  -> Pedestrian
    if actor_type_id.startswith("vehicle."):
        return "Car"
    if actor_type_id.startswith("walker.pedestrian"):
        return "Pedestrian"
    return None

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def split_by_scene_index(items, val_ratio=0.1):
    # items: list of (scene_id, frame_path, ann_path, meta)
    from collections import defaultdict
    by_scene = defaultdict(list)
    for it in items:
        by_scene[it['scene_id']].append(it)
    scene_ids = list(by_scene.keys())
    scene_ids.sort()
    n_val = max(1, int(round(len(scene_ids) * val_ratio)))
    val_scenes = set(scene_ids[::max(1, len(scene_ids)//n_val)])
    train, val = [], []
    for sid, arr in by_scene.items():
        (val if sid in val_scenes else train).extend(arr)
    return train, val
