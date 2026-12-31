import json
import sys
from pathlib import Path
for p in sorted(Path(sys.argv[1]).glob('*.json')):
    if p.stat().st_size == 0:
        continue
    r=json.loads(p.read_text())
    m=r['metrics']
    print(p.stem, r['counts']['pass'], r['elapsed_sec'])
    print('pooled',' '.join(f'{x:.6f}' for x in m['pooled'].values()))
    print('max',' '.join(f"{max(d[k] for d in m['regimes'].values()):.6f}" for k in ['gain_adj','light','motion','noise','spectrum']))
