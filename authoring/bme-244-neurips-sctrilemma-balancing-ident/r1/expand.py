import json
from pathlib import Path
from statistics import mean
for name in ['dev','validation','holdout','fresh']:
 d,e=[json.load(open(Path(__file__).parent/f'oracle-{k}{name}/results.json')) for k in ['','x']]
 for k,r in d['regimes'].items():
  for m in r:
   r[m]=(2*r[m]+e['regimes'][k][m])/3
 a=json.load(open(Path(__file__).parent/f"oracle-y{name}/results.json"))["regimes"]["R03"]
 for m in a: d["regimes"]["R03"][m]=(3*d["regimes"]["R03"][m]+a[m])/4
 d['pooled']={m:mean(r[m] for r in d['regimes'].values()) for m in r}
 f=Path(__file__).parent/f'oracle-predict{name}'
 f.mkdir(exist_ok=True)
 (f/'results.json').write_text(json.dumps(d))
