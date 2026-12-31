from summary import parse
from pathlib import Path
for s in ['blind','fresh','dev']:
    if not Path('extra'+s+'.log').exists():continue
    _,r=parse('release/'+s+'1.log')
    _,b=parse('extra'+s+'.log')
    mix=[[.6*x+.4*y for x,y in zip(a,b)] for a,b in zip(r,b)]
    if not mix: continue
    print(s,len(mix))
    for mode,values in [('pool',[sum(y)/len(y) for y in zip(*mix)]),('max',list(map(max,zip(*mix)))),('F>=18',list(map(max,zip(*[x for i,x in enumerate(mix) if i not in [7,11]])))),('F<18',list(map(max,zip(*[x for i,x in enumerate(mix) if i in [7,11]]))))]:
        print(mode,' '.join('%.6f'%v for v in values))
