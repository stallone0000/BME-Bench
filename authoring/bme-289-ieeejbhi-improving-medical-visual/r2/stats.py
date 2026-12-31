import json,sys
from pathlib import Path
for l in sys.argv[1:]:
 d=json.loads(Path(l+'.json').read_text())
 print(l,d['counts'],d['runtime_sec'],d['memory_mib']['total'])
 for k,v in dict(d['regimes'],pooled=d['pooled'],maximum=d['max_regime']).items():
  print(f'{k:26}',*(f'{x:.5f}' for x in v.values()))
