import itertools,random,sys,numpy as np
from population import support
from verify import counts
import pipeline,v_optimizer
rng=random.Random(222)
cases=[]
for _ in range(80):
    n=rng.randint(3,7)
    k=rng.randint(2,min(4,n))
    p=[-1]+[rng.randrange(i) for i in range(1,n)]
    u=np.zeros((k,n+1))
    for s in range(k):u[s,rng.randint(1,n)]=.1
    for i in range(n):
        if i not in p or rng.random()<.5:u[rng.randrange(k),i+1]=.1
    cases.append(dict(parent=p,U=u.tolist(),snv=[0]+[1]*(n-1),O=[0]+[1/(k-1)]*(k-1)))
total=repeats=0
for a,(x,y),oracle in zip(cases,support(cases,'/tmp/truth'),v_optimizer.search([pipeline.expand(a) for a in cases])):
    n=len(a['parent'])
    k=len(a['O'])
    labels=[[0,*t] for t in itertools.product(range(k),repeat=n-1)]
    total+=len(labels)
    raw=[counts(a,t) for t in labels]
    rep=[r for c,r in raw]
    repeats+=sum(r>0 for r in rep)
    assert pipeline.recurrences(a,labels)==rep
    triples={tuple(v) for v,r in raw}
    good={t for t in triples if not any(z!=t and all(i<=j for i,j in zip(z,t)) for z in triples)}
    truth={tuple(t):tuple(v) for t,(v,r) in zip(labels,raw) if tuple(v) in good}
    assert truth=={tuple(t):tuple(v) for t,v in zip(y,x)}
    assert set(truth)==set(map(tuple,oracle))
print(len(cases),total,repeats)
