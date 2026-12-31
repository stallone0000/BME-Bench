import itertools, sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import pandas as pd
import evidence as ev
from verify import graph
from cases import make

def expected(ys):
    n = [ys.count(c) for c in range(10)]
    if n[9]==len(ys):
        return 9
    if n[8]>sum(n[:8]):
        return 8
    fam = max([(3,4),(0,1,2,6),(5,7)],key=lambda g:sum(n[i] for i in g))
    if fam==(5,7):
        return max(fam,key=n.__getitem__)
    if 6 in fam and n[6]*2>=sum(n[i] for i in fam):
        return 6
    a,b=(3,4) if 3 in fam else (1,2)
    for u,v in [(a,b),(b,a)]:
        if n[u] and n[u]>=2*n[v]:
            return u
    return 0

total=0
for n in range(1,9):
    for multiset in itertools.combinations_with_replacement(range(10),n):
        ys=[ev.labels[i] for i in multiset if i!=9]
        actual=ev._aggregate_relation_within_doc(ys) if ys else 'Unrelated'
        assert actual==ev.labels[expected(multiset)],multiset
        total+=1
print('Exhaustive document multiset checks',total)
for k in (0,3,11):
    raw,y=make(34092857,k)
    f=ev.normalize(raw)
    assert f.block.nunique()==4800 and f.edge.nunique()==320
    assert len(f)<30000 and np.all((f.audit==-1)|(f.audit==y))
    pairs=[tuple(sorted((a,b))) for a,b in zip(f.e1_text,f.e2_text)]
    assert len(set(zip(pairs,f.edge)))==320
    doc,combo=graph(f,y)
    signed=[0,1,-1,1,-1,1,0,-1,0,0]
    bucket={}
    for i,rows in f.groupby('block'):
        val=expected(y[rows.index].tolist())
        assert doc[i]==val
        key=(rows.e1_str_norm.iloc[0],rows.e2_str_norm.iloc[0])
        bucket.setdefault(key,[]).append(val)
    for edge,vals in bucket.items():
        a=sum(z<8 for z in vals)
        n=sum(z<9 for z in vals)
        effect=sum(signed[z] for z in vals)
        if not n:
            assert edge not in combo.index
        else:
            assert list(combo.loc[edge])==[round(a/n,4),round(effect/max(a,1),4)]
    print('Checked normalized graph',k,len(bucket))
