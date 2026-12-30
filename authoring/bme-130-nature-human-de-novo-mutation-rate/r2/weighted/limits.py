from pathlib import Path
import json, sys, os
import numpy as np
r=Path(__file__).parent
def losses(name):
    lines=(r/'logs'/(name+'.log')).read_text().splitlines()
    d=json.loads(next(x for x in lines if x.startswith('{"cases"')))
    return np.array([x['value'] for x in d['cases'] if 'axis' in x]).reshape(5,6)
x=np.array([losses(n) for n in sys.argv[1:]])
avg=x.mean(0)
# The other pilot used identical event/call/rate scoring and unrooted recurrence.
# Use its last four axes too. Its two unweighted donor axes are incomparable.
prior=losses('cal2')
prior[:,5]=np.sqrt(prior[:,5])
avg[:,2:]=(avg[:,2:]*len(x)+prior[:,2:])/(len(x)+1)
ceil=np.vectorize(lambda v:float('%.4g'%v))(avg/.805)
print('room', (100*(1-x/ceil)).round(2))
s=Path('tests/score.py')
s.write_text(s.read_text().replace('limits=np.ones((5,6))','limits=np.array([\n    '+',\n    '.join(map(str,ceil.tolist()))+'])').replace('inheritance crossover','inheritance change'))
with open('environment/CONTRACT.md','a') as f:
    for n,values in zip(['Tracts','Phase','Recurrence','Validation','Pooled'],ceil):
        print('|',n,'|',' | '.join(map(str,values)),'|',file=f)
