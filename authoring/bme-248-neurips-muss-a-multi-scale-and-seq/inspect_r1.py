from pathlib import Path
import json,sys
a=Path(__file__).resolve().parent
for arg in sys.argv[1:]:
 f=a/'r1-evidence'/(arg+'.json')
 if not f.exists() or not f.stat().st_size: continue
 d=json.loads(f.read_text())
 s=d.get('summary',{})
 print(arg,d['counts'],s.get('elapsed_sec'))
 for group in ['pooled','max_regime']:
  print(group,' '.join('%.5f'%v for v in s.get(group,{}).values()))
 for r in s.get('regimes',[]):
  print(r['regime'][:3],' '.join('%.5f'%v for v in list(r.values())[1:]))
