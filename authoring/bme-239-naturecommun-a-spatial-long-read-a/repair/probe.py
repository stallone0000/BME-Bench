import sys, json
sys.path[:0] = ['/workspace','/tests']
import generator as g
from pipeline import Stream
from collections import Counter, defaultdict
from itertools import combinations
def test(k,seed):
    p=g.generate_panel(k,seed)
    stream=Stream(p['whitelist'],p['short_reads'],p['fragment_starts'])
    rows=[stream.push(x) for x in p['batches']]
    pred=defaultdict(set)
    for row in rows:
        for _,label,ids in row:
            pred[(p['meta'][ids[0]][0],*label)].update(ids)
    fam=[sorted({p['truth'][i] for i in ids if p['truth'][i]}) for ids in pred.values()]
    d=Counter(sum(u!=v for u,v in zip(x[2],y[2])) for f in fam for x,y in combinations(f,2) if x[1]==y[1])
    print(k,seed,g.score_panel(p,rows),len(fam),sum(len(f)>1 for f in fam),d)
test('crowd',730300)
from umi_filtering import fit_offset, lib
from types import SimpleNamespace
tag='ACGTACGTACGTAC'
def clean(u,q=22):
    s = g.PRIMER+tag[:8]+g.LINKER+tag[8:]+u+g.TAIL+'A'*148
    return (1,[[30,500],[600,1200]],s,[q]*len(s))
a='ACCTCGGAC'
b='ACCTCGGAG'
c='ACCTCAAAA'
for catalog in [(),(a,),(b,),(a,b)]:
    t=Stream([tag],{1:tuple((tag,u,10) for u in catalog)},{1:{(tag,u):1100 for u in catalog}})
    result=t.push([clean(a),clean(b)])
    print(catalog,result)
    assert {x[1][1] for x in result}=={a,b}
t=Stream([tag],{})
for suffix in ('AA','CC','GG'):
    t.push([clean('AAACCCC'+suffix,12),clean('AAAACCC'+suffix,12)])
for bucket in t.reducer.history[1].values():
    for group in bucket:
        assert all(lib.distance9(m.evidence[1],n.evidence[1])<=2 for m,n in combinations(group,2))
def spread(scale):
    ms=[]
    starts={}
    for i in range(-6,7):
        u=str(i).encode()
        starts[tag,u]=900
        m=SimpleNamespace(corrected_exons=[(700,1000+i*scale)],evidence=({tag:0.},u,None,None))
        ms.extend([m]*(100 if i==6 else 1))
    return fit_offset(ms,starts,defaultdict(list))
print('dispersions',spread(1),spread(5))
assert spread(5)[0]==100 and spread(5)[1]>2*spread(1)[1]
