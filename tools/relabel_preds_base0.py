import json, argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--in_dump', required=True)
ap.add_argument('--out_dump', required=True)
args = ap.parse_args()

inp = Path(args.in_dump); outp = Path(args.out_dump)
outp.mkdir(parents=True, exist_ok=True)

# 只需 preds.jsonl；可选：frames/若有可忽略
with open(inp/'preds.jsonl','r') as fi, open(outp/'preds.jsonl','w') as fo:
    for line in fi:
        r = json.loads(line)
        r['labels'] = [int(x)-1 for x in r.get('labels', [])]
        fo.write(json.dumps(r) + '\n')

print("[ok] wrote", outp/'preds.jsonl')
