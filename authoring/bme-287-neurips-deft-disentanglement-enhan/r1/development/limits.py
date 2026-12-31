"""Choose one set of limits using development runs only."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent.parent.parent
task=root.parents[1]/'tasks'/root.name
runs=[json.loads(p.read_text())['metrics'] for p in sorted((root/'results/r1/design').glob('*/results.json'))]
terms=list(runs[0]['pooled'])
limits={}
for g in runs[0]:
    scores=np.array([[v['value'] for v in r[g].values()] for r in runs])
    lo=scores.max(0)/.849
    hi=scores.min(0)/.761
    target=scores.mean(0)/.803
    cap=np.round(np.clip(target,lo,np.maximum(hi,lo)),4)
    limits[g]=cap.tolist()
    print(g,cap,'range',np.round(100*(1-scores/cap),1))
if 'write' in sys.argv:
    assert len(runs)==3
    f=task/'tests/verify_b.py'
    s=f.read_text()
    f.write_text(s[:s.index("LIMITS =")]+'LIMITS = {\n'+''.join(f'    "{k}": {v},\n' for k,v in limits.items())+'}\n'+s[s.index("MAX_RUNTIME_SEC ="):])
    p=task/'environment/CONTRACT.md'
    s=p.read_text()
    table='| Scope | '+' | '.join(k.title() for k in terms)+' |\n|---|'+'---:|'*6
    for g,v in limits.items():
        table+='\n| '+g.title()+' | '+' | '.join(f'{x:.4f}' for x in v)+' |'
    p.write_text(s[:s.rindex('TABLE')]+table+s[s.rindex('TABLE')+5:])
