"""Apply limits from development runs only, then synchronize the public table."""
from pathlib import Path
import sys,json,statistics,math
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/hidden_suite.py'
doc=t/'environment/CONTRACT.md'
def values(n):
    d=json.load(open(a/'r2-results'/n/'results.json'))['metrics']
    return {**d['regimes'],'Pooled':d['pooled']}
runs=[values(n) for n in sys.argv[1:]]
caps={}
for group,row in runs[0].items():
    caps[group]={}
    for axis in row:
        scores=[r[group][axis] for r in runs]
        low=max(scores)/.8499
        high=min(scores)/.7601
        if low>high:
            print('unstable',group,axis,low,high)
        target=statistics.mean(scores)/.805
        cap=round(min(max(target,low),high) if low<=high else target,4)
        caps[group][axis]=cap
        print(group,axis,cap,*['%.2f'%(100*(1-s/cap)) for s in scores])
s=p.read_text()
start=s.index('CAPS = ')
end=s.index('\n\n',start)
p.write_text(s[:start]+'CAPS = {\n'+''.join('    "'+g+'": '+json.dumps(d)+',\n' for g,d in caps.items())+'}'+s[end:])
s=doc.read_text()
start=s.index('| Skew |')
end=s.index('\n\n',start)
doc.write_text(s[:start]+'\n'.join('| '+g+' | '+' | '.join(map(str,d.values()))+' |' for g,d in caps.items())+s[end:])
