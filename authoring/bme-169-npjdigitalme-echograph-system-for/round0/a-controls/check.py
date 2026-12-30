"""Private arithmetic cross-check on small problems, separate from the worker."""
from itertools import product
from collections import Counter
import sys
sys.path[:0]=['/workspace','/tests']
from reader import extract, materialize
from relation import RelationExtractor
from rewards import compute_reward
from phantom import case
from measure import evaluate, ledger, facts
import numpy as np

model = RelationExtractor()
# Direct summation over all graphs and all nine mode sequences.
for seed in range(6):
    d=case(seed,0,0)
    d['sentences']=d['sentences'][:2]
    d['links']=d['links'][:1]
    d=extract(d,model)
    x=model.decode(d)
    y=[[compute_reward(materialize(s,a),materialize(s),'audit')
        for s,a in zip(d['sentences'],p)] for p in x]
    val=evaluate(d,[x,y])
    t,b=zip(*(ledger(s) for s in d['sentences']))
    choices=list(product(*t))
    mass=[]
    for u,v in choices:
        mass.append(sum(np.exp(d['initial'][i]+d['links'][0][i][j]+
                               t[0][u][4][i]+t[1][v][4][j]) for i,j in product(range(3),repeat=2)))
    weights=np.array(mass)/sum(mass)
    q=Counter(tuple(tuple(a) for a in p) for p in x)
    moments=[Counter() for _ in range(4)]
    pm=np.zeros(sum(b)+1)
    qm=np.zeros_like(pm)
    for pair,p in zip(choices,weights):
        r=q[pair]/16.
        records=[table[key] for table,key in zip(t,pair)]
        credits=tuple(rec[3] for rec in records)
        pm[sum(credits)]+=p
        qm[sum(credits)]+=r
        moments[3][credits]+=p-r
        for h,rec in enumerate(records):
            for k in range(3):
                for key in rec[k]:
                    moments[k][(h,key)]+=p-r
    g=[len(s['groups']) for s in d['sentences']]
    brute=[sum(u*u/g[h]/2 for (h,key),u in moments[i].items()) for i in range(2)]
    brute.append(sum(u*u*key[-1]/b[h]/2 for (h,key),u in moments[2].items()))
    brute.append(sum(u*u for u in moments[3].values()))
    c=pm.cumsum()[:-1]
    brute.append(abs(c-qm.cumsum()[:-1]).sum()/(.00050*sum(b)+sum(min(abs(a-j/16) for j in range(17)) for a in c)))
    print(seed,len(choices)*9,max(abs(val-brute)))
    np.testing.assert_allclose(val,brute,atol=1e-10,rtol=0)
    y[0][0][0]+=1
    try:
        evaluate(d,[x,y])
    except ValueError:
        pass
    else:
        raise AssertionError('bad counts accepted')

for seed in (938717,1162310862):
    total=0
    kinds=Counter()
    for r,k in product(range(12),range(12)):
        d=extract(case(seed,r,k),model)
        for s in d['sentences']:
            total+=1
            assert len(s['groups'])<=6
            for group in s['groups']:
                assert len(group)<=3
                for alt in group:
                    assert max(map(abs,alt[-1]+alt[-2]))<=12
                    kinds[alt[3]]+=1
    print(seed,total,kinds)
