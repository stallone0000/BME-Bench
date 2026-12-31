from pathlib import Path
import json,sys
for f in sys.argv[1:]:
    p=Path(f)
    if p.stat().st_size==0: continue
    d=json.loads(p.read_text())
    print(f,d['reward'],d['timing'])
    for r,m in d['metrics'].items():
        print(r.ljust(22),*(f'{x:.6f}' for x in m.values()))
