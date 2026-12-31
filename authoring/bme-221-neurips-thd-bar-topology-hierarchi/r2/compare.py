import sys
from pathlib import Path
from show import read
def inspect(name):
    d,val=read(name)
    print(name,d['counts'],d['elapsed_sec'],d['reward'])
    hs=[]
    for k in d['cases']:
        m=k.get('metrics',{})
        if 'value' in m:
            h=m['headroom_pct']
            hs.append(h)
            if h<15 or h>24:print(k['name'], k['detail'])
        elif not k['passed']:print(k['name'], k['detail'][:80])
    if hs: print('range',min(hs),max(hs))
for n in sys.argv[1:]:
 if (Path('r2')/n/'results.json').exists():inspect(n)
