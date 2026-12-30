import json,ast
from pathlib import Path
limits=ast.literal_eval(next(x.value for x in ast.parse(Path('set_limits.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='limits'))
for ax,lim in limits.items():
    for k,l in zip(('pooled','worst'),lim):
        vals=[json.loads(Path('repair/'+n+'.json').read_text())['summary'][ax][k] for n in ('dev1','stress1','confirmation1')]
        print(ax,k,*[round(x,6) for x in vals], 'margins',*[round(100*(1-x/l),2) for x in vals], 'caps',*[round(z,6) for z in (max(vals)/.85,min(vals)/.72)])
