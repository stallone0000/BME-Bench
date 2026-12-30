import sys,json
from pathlib import Path
for p in sys.argv[1:]:
 s=Path(p).read_text()
 if not s:continue
 d=json.loads(s[s.index('{\n'):])
 print(p,d['counts'],d['sec'])
 print([x['reason'] for x in d['cases'] if 'reason' in x][:2])
 for f in sorted({x['family'] for x in d['cases'] if 'value' in x}):
  v=[x['value'] or 0 for x in d['cases'] if 'value' in x and x['family']==f]
  print(f,*(round(max(v[j::6]),7) for j in range(6)))
