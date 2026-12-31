from pathlib import Path
import sys,json
r=Path(__file__).resolve().parent
for name in sys.argv[1:]:
    print(name)
    if not (r/name/'results.json').exists():continue
    j=json.loads((r/name/'results.json').read_text())
    for k,v in {**j['regime_scores'],'Pooled':j['pooled_scores']}.items():
        print(k,*['%.3f'%(100*(1-x/j['ceilings'][k][m])) for m,x in v.items()])
