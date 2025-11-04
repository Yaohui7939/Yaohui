
import csv, numpy as np, matplotlib.pyplot as plt
def read_ms(csv_path):
    ms=[]
    with open(csv_path,'r',newline='') as f:
        rd=csv.DictReader(f)
        cand=[k for k in rd.fieldnames if 'ms' in k.lower() or 'time' in k.lower()]
        key=cand[0] if cand else rd.fieldnames[0]
        for r in rd:
            try: ms.append(float(r[key]))
            except: pass
    return np.array(ms)
pp=read_ms('vis_pp_nf_360/stats.csv')
pr=read_ms('vis_rcnn_nf_360/stats.csv')
labels=['PointPillars','PointRCNN']; vals=[pp.mean(), pr.mean()]
plt.figure(figsize=(5,3.2)); plt.bar(labels, vals)
plt.ylabel('Latency (ms, mean)'); plt.title('CARLA NightFog')
plt.tight_layout(); plt.savefig('latency_compare.png', dpi=160)
print('[SAVE] latency_compare.png')
