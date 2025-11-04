#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, argparse, pickle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据根目录（含 infos_*.pkl）")
    ap.add_argument("--names", nargs="+", required=True, help="例如 infos_train_mini.pkl infos_val_mini.pkl")
    args = ap.parse_args()

    for nm in args.names:
        p = os.path.join(args.root, nm)
        if not os.path.exists(p):
            print(f"{nm}: 文件不存在 -> {p}")
            continue
        with open(p, "rb") as f:
            infos = pickle.load(f)
        print(f"{nm}: {len(infos)} frames")

if __name__ == "__main__":
    main()
