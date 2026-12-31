from pathlib import Path
import sys,json
a=Path(__file__).resolve().parent
for case in sys.argv[1:]:
 p=a/'evidence/r2'/case/'results.json'
 if not p.exists(): continue
 j=json.loads(p.read_text())
 print(case,j['reward'],j.get('elapsed_sec'),j['counts'],j.get('memory'))
 for k,v in list(j.get('regimes',{}).items())+[('pooled',j.get('pooled',{}))]:
    print(k[:12],*v.get('means',{}).values(),v.get('passed'),v.get('first_errors',[])[:1])
