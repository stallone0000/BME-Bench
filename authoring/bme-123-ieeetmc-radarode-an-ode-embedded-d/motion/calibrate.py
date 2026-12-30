from pathlib import Path
import sys
from inspect_runs import rows
from groups import regimes
import numpy as np
t=Path(sys.argv[1])
x=np.stack([rows("pilot"+str(seed)) for seed in (805173,1846037,7209381)]+[rows("serial/fresh"),rows("calibration2/fresh")])
# Choose caps in the intersection of the calibration ranges.
lo=x.max(0)/.839
hi=x.min(0)/.762
caps=np.maximum(lo,np.minimum(hi,x.mean(0)/.791))
caps=np.round(caps*[1000,1000,1000,100000,1000000,100000])/[1000,1000,1000,100000,1000000,100000]
print('range',100*(1-(x/caps).max()),100*(1-(x/caps).min()))
names=list(regimes())
p=t/'tests/check.py'
s=Path('parallel.py').read_text()
s=s[:s.index('limits=')]+'def regimes'+Path('groups.py').read_text().split('def regimes')[1]+'\nlimits = {\n'+''.join(f'    {n!r}: {c.tolist()},\n' for n,c in zip(names,caps))+'}\n'+s[s.index('axes='):]
s=s[:s.index('for j,group')]+'''for group, mask in regimes().items():
    m = metrics[mask].mean(0)
    for axis,x,cap in zip(axes,m,limits[group]):
'''+s[s.index('        record(axis'):]
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('There are four regimes of 40 sessions each.', 'There are 160 sessions in four disjoint families of 40 each.').replace('within each regime and separately over all 160 sessions.', 'over the indicated sessions. The first four regimes are the families. Eight additional regimes overlap them and test two receiver interference levels, two pacing profiles and all four combinations. Sparse and Dense have 80 sessions each. Fast has 64 and Long has 96, each split equally between interference levels. Membership is fixed by the acquisition design, independent of predictions. Pooled counts every session once.')
s=s[:s.index('| Recovery |')]+''.join('| '+n+' | '+' | '.join(map(str,c))+' |\n' for n,c in zip(names,caps))+'\n'+s[s.index('Reward is'):].replace('all 30 error','all 78 error')
p.write_text(s)
