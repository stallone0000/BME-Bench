import numpy as np
from verify import measure, generate, REGIMES
from graph import retrieve
from reranker import GraphReranker

r=np.random.default_rng(1389)
failures=0
for regime in REGIMES:
    c,t=generate(r,regime)
    order,calls,y=t
    p=np.eye(5)[order].transpose(0,2,1)
    assert np.all(measure(c,t,(p,y))[:,0]==0)
    case=retrieve(c,GraphReranker())
    for j,genes in enumerate(case['panels']):
        for col,gene in enumerate(genes):
            available={m['row']:m['id'] for m in case['candidates'][gene] if not (m['family'] or m['planned'] or m['call']=='NA')}
            for row,block in enumerate(order[j]):
                assert y[j,block,col]==available.get(row,-1)
    def reject(pp,yy):
        global failures
        try:
            measure(c,t,(pp,yy))
        except ValueError:
            failures+=1
            return
        raise AssertionError
    reject(p[:7],y)
    reject(p,y.astype(float))
    reject(p*0.9,y)
    reject(p*np.nan,y)
    reject(p,np.full_like(y,-2))
    for attr in ['family','planned','NA']:
        gene,hit=next((g,m) for g,hits in case['candidates'].items() for m in hits
                    if (m['call']=='NA' if attr=='NA' else m[attr]))
        z=np.full_like(y,-1)
        b,j=next((b,genes.index(gene)) for b,genes in enumerate(case['panels']) if gene in genes)
        z[b,0,j]=hit['id']
        reject(p,z)
    b,s,g=np.argwhere(y!=-1)[0]
    z=np.full_like(y,-1)
    z[b,0,g]=z[b,1,g]=y[b,s,g]
    reject(p,z)
    z=np.full_like(y,-1)
    z[b,s,1-g]=y[b,s,g]
    reject(p,z)
    z=np.full_like(y,-1)
    b,s,u=next((b,s,u) for b,s,u in np.ndindex(8,5,5) if s!=u and y[b,s,0]!=-1 and y[b,u,1]!=-1)
    z[b,s]=[y[b,s,0],y[b,u,1]]
    reject(p,z)
print('Zero loss for perfect attribution and recovered every eligible sentence in 12 independent charts.')
print('Invalid outputs rejected:',failures)
