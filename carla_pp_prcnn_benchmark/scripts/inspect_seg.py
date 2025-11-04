#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seg", required=True)
args = ap.parse_args()

p = Path(args.seg).resolve()
print("[seg]", p)
for sub in sorted(p.glob("**/*"))[:200]:
    try:
        rel = sub.relative_to(p)
    except Exception:
        rel = sub
    print(rel)
