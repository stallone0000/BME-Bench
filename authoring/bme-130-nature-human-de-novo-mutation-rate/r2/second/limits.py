from pathlib import Path
import json, sys, os
import numpy as np
r=Path(__file__).parent
def losses(name):
    lines=(r/'logs'/(name+'.log')).read_text().splitlines()
    d=json.loads(next(x for x in lines if x.startswith('{"cases"')))
    return np.array([x['value'] for x in d['cases'] if 'axis' in x]).reshape(5,6)
x=np.array([losses(n) for n in sys.argv[1:]])
avg=(x.max(0)+x.min(0))*.5
ceil=np.vectorize(lambda v:float('%.4g'%v))(avg/.805)
print('room', (100*(1-x/ceil)).round(2))
s=Path('tests/score.py')
s.write_text(s.read_text().replace('limits=np.ones((5,6))','limits=np.array([\n    '+',\n    '.join(map(str,ceil.tolist()))+'])').replace('inheritance crossover','inheritance change'))
with open('environment/CONTRACT.md','a') as f:
    for n,values in zip(['Tracts','Phase','Recurrence','Validation','Pooled'],ceil):
        print('|',n,'|',' | '.join(map(str,values)),'|',file=f)
