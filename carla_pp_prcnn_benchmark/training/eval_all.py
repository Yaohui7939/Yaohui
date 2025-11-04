#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate latest ckpts for PP & PRCNN (global mAP) and write reports/metrics.csv.
"""
import os, re, csv, argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPCDET_ROOT = Path(os.environ.get("OPCDET_ROOT", str(Path.home() / "OpenPCDet")))

VAL_INFO = ROOT / "data/custom_infos/infos_val.pkl"
REPORTS_DIR = ROOT / "reports"
METRICS_CSV = REPORTS_DIR / "metrics.csv"
TEST_CFG_DIR = ROOT / "generated_cfgs/test"

MODELS = [
    ("PointPillars", ROOT / "training/cfgs/carla_custom_pointpillars.yaml", "carla_pp"),
    ("PointRCNN",    ROOT / "training/cfgs/carla_custom_pointrcnn.yaml",  "carla_prcnn"),
]

def find_latest_ckpt(tag: str):
    # Search in OpenPCDet/output by tag; prefer newer files
    out_dir = OPCDET_ROOT / "output"
    if not out_dir.exists():
        return None
    cands = sorted(out_dir.rglob(f"*{tag}*/*.pth"))
    return cands[-1] if cands else None

def run_test(cfg_path: Path, ckpt_path: Path):
    cfg_path = str(cfg_path)
    cmd = ["python", "tools/test.py", "--cfg_file", cfg_path, "--ckpt", str(ckpt_path), "--show_progressbar", "False"]
    print("[Eval]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(OPCDET_ROOT), capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    # Try several regex patterns to extract 3D AP (Moderate)
    ap3d = -1.0
    # Pattern 1: single-line summary (some versions print mAP)
    m = re.search(r"\n3d\s+mAP:\s*([0-9.]+)", out)
    if m: ap3d = float(m.group(1))
    # Pattern 2: per-class lines (Moderate)
    if ap3d < 0:
        m = re.search(r"Overall\s+APbev@R40\s*.*\n.*Moderate:\s*([0-9.]+)", out)
        if m: ap3d = float(m.group(1))
    if ap3d < 0:
        m = re.search(r"Overall\s+AP3D@R40\s*.*\n.*Moderate:\s*([0-9.]+)", out)
        if m: ap3d = float(m.group(1))
    return ap3d, out, proc.returncode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-info", default=str(VAL_INFO))
    parser.add_argument("--metrics", default=str(METRICS_CSV))
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_CFG_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name, cfg, tag in MODELS:
        ckpt = find_latest_ckpt(tag)
        if ckpt is None:
            print(f"[Warn] No checkpoint found for {model_name} (tag={tag}) under {OPCDET_ROOT}/output")
            continue
        ap3d, out, code = run_test(cfg, ckpt)
        rows.append(dict(model=model_name, subset="global", metric="mAP_3d", value=f"{ap3d:.3f}"))
        # Save raw log for reference
        log_path = REPORTS_DIR / f"test_log_{model_name}.txt"
        log_path.write_text(out)

    if not rows:
        print("[Warn] No metrics to write (did training finish?)")
        sys.exit(1)

    with open(args.metrics, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model","subset","metric","value"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("Metrics saved to", args.metrics)

if __name__ == "__main__":
    main()
