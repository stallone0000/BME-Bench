import sys,json
from pathlib import Path
r=Path(__file__).resolve().parent
for arg in sys.argv[1:]:
    path=r/(arg+'.json')
    if not path.exists() or not path.stat().st_size: continue
    d=json.loads(path.read_text())
    print(arg,d['reward'],d['counts'],d['resources']['combined_driver_sec'],d['wall_s'])
    for k,row in d['metrics'].items():
        print(k,' '.join(f'{n}={100*(1-x/d["ceilings"][k][n]):.2f}' for n,x in row.items() if x is not None))
    for v in d['cases']:
        if not v['passed'] and 'dispatch' in v['name'] and 'cohort' in v['name']:print(v['detail'][:110])
