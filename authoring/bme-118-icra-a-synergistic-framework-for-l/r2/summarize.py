from pathlib import Path
import re, json, ast, sys, math
from show import fields,read
from limits import lengths
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
def constant(name):
    return ast.literal_eval(re.search('^'+name+' = (.+)',(t/'tests/grade.py').read_text(),re.M)[1])
pool=constant('POOL_LIMIT')
run=constant('RUN_LIMIT')
peaks=constant('TIP, DOSE, GAP, WORK')
labels=['pooled '+s for s in fields[:6]]+['worst '+s for s in fields[:6]]+fields[6:10]+['trim / (1.02 R)','increment / (0.76 R)','command / (0.87 C)']
limits=pool+run+peaks+[1,1,1]
def check(name):
    log=(Path(name)/'run.log').read_text()
    reward=float(re.search(r'reward ([01]\.0)',log)[1])
    seconds=float(re.search(r'seconds (\d+\.\d+)',log)[1])
    mem=int(re.search('peak (\\d+)',log)[1])
    data=json.loads((Path(name)/'results.json').read_text())
    cases=data['cases']
    assert (reward==1)==(all(c['pass'] for c in cases) and len(cases)==16)
    assert len(cases)==16, (name,len(cases))
    rows=read(name)
    x=[r for n,r in rows[:-1]]
    extrema=[max(v) for v in zip(*x)]
    extrema[8]=min(r[8] for r in x)
    rms=[math.sqrt(sum(l*r[j]**2 for l,r in zip(lengths,x))/sum(lengths)) for j in range(6)]
    assert max(abs(v-y) for v,y in zip(rms,rows[-1][1]))<1e-8
    fail={}
    for c,(_,r) in zip(cases[1:-1],rows[:-1]):
        bad=[k for k,v,b in zip(fields,r,run+peaks) if (v<b if k=='min_gap' else v>b)]
        if c["overtravel"]>1e-7: bad.append("actuator")
        assert c['pass']==(not bad),c
        if bad:fail[c['name']]=bad
    assert cases[-1]['pass']==all(v<=b for v,b in zip(rms,pool))
    failgroups=sorted(set(key.split('/')[0] for key in fail))
    values=rms+extrema
    margins=[v/b-1 if k=='min_gap' else 1-v/b for k,b,v in zip(labels,limits,values)]
    return dict(reward=reward,seconds=seconds,peak=mem,counts=data['counts'],failed_regimes=failgroups,
          failed_cases=fail,values=values,margins=margins)
if __name__=='__main__':
    for n in sys.argv[1:]:
        if not (Path(n)/'results.json').exists():continue
        d=check(n)
        print(n,d['seconds'],d['reward'],d['counts'],d['failed_regimes'])
        if d['reward']==1:
            print(' '.join(f'{k} {v*100:.2f}%' for k,v in zip(labels,d['margins'])))
