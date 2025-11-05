#!/usr/bin/env python
"""
Create a smaller subset infos pkl from a (large) nuScenes infos_*.pkl.
Keeps structure (list or dict with "infos").
Usage:
  python scripts/nus_subset_from_infos.py --in data/nuscenes/infos_val.pkl --out data/nuscenes/infos_val_subset.pkl --num 2000
  or sample every k frames:
  python scripts/nus_subset_from_infos.py --in ... --out ... --stride 5
"""
import argparse, pickle, os, sys, random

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
    with open(out_path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[✓] Wrote {out_path} with {len(infos)} samples.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--num", type=int, default=None, help="Keep first N samples.")
    ap.add_argument("--stride", type=int, default=None, help="Keep every K-th sample (1=keep all).")
    args = ap.parse_args()

    container, infos, is_dict = load_infos(args.inp)
    n = len(infos)
    if n == 0:
        print("No samples in input.", file=sys.stderr); sys.exit(1)

    if args.num is not None and args.stride is not None:
        print("Use either --num or --stride, not both.", file=sys.stderr); sys.exit(2)

    if args.num is not None:
        kept = infos[:max(0, min(args.num, n))]
        print(f"[i] Keep first {len(kept)}/{n}.")
    elif args.stride is not None and args.stride > 1:
        kept = infos[::args.stride]
        print(f"[i] Keep every {args.stride}-th -> {len(kept)}/{n}.")
    else:
        kept = infos
        print(f"[i] No subsetting -> {n}.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_infos(container, kept, is_dict, args.out)

if __name__ == "__main__":
    main()
