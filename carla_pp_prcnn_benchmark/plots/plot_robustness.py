
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, pandas as pd, matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.metrics)
    # Expect at least 'global' rows; robustness by weather would require extended eval; here plot global comparison.
    df = df[(df['metric']=='mAP_3d')]
    pivot = df.pivot(index='subset', columns='model', values='value')
    pivot = pivot.astype(float)
    pivot.plot(kind='line', marker='o')
    plt.title('Model Robustness (mAP by subset)')
    plt.xlabel('Subset')
    plt.ylabel('mAP_3d')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out)
    print("Saved plot:", args.out)

if __name__ == "__main__":
    main()
