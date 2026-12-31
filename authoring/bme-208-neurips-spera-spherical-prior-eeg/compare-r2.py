from pathlib import Path
import json,sys
for arg in sys.argv[1:]:
 p=Path(__file__).parent/'logs/r2'/arg/'results.json'
 if not p.exists(): print(arg,'running');continue
 d=json.loads(p.read_text())
 print(arg,d['resource'],d['counts'])
 for name,vals in d['metrics'].items():
  print(name,*(round(v,4) for v in vals.values()))
