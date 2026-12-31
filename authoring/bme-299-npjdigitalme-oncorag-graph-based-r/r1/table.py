import json,sys
from pathlib import Path
for x in sys.argv[1:]:
 r=json.loads((Path(__file__).parent/x/'results.json').read_text())
 print(x,r['elapsed_sec'],r['reward'])
 d=r['summary']
 for n,m in [(k,v['raw']) for k,v in d['regimes'].items()]+[('pooled',d['pooled']),('worst',d['worst_regime'])]:
  print(n.ljust(31),*[f'{v:.6f}' for v in m.values()])
