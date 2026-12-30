import numpy as np
import sys
sys.path[:0]=['/workspace','/tests']
import verify, hidden_suite as suite, pipeline
from verify import ReferenceOracle as Ref
from engine import reduce_panel

rng = np.random.default_rng(32467332)
tiles=np.load('/tests/tiles.npz',allow_pickle=False)
panel=suite.build_nanopore_panel(tiles)
nlocked=changed=0
for i,w in enumerate(panel):
    obs,pos,p,ds,k = [w[a] for a in ('obs','pos','paths','depths','k')]
    r=len(obs)
    assert np.all(np.sort(p)==np.arange(r)) and k==3*r
    assert len(np.unique(p[:,[0,-1]],axis=0))==len(p)
    assert len(pos)<=768 and (np.diff(ds)>0).all()
    for e in [0,-1]:
        assert (np.bincount(p[:,e])==len(p)//r).all()
    if i%7:continue
    g,c,z,ids = pipeline.evaluate(obs,pos,p,ds,k)
    # Direct implementation of the public definition from ungapped strings.
    h=len(ds)
    hold=z.copy()
    for j in range(len(p)):
        calls=[''.join(row).replace('*','') for row in g[j*h:(j+1)*h]]
        for t in range(1,h-1):
            if calls[t-1]==calls[t]:
                nlocked+=1
                changed+=int(any(s!=calls[t] for s in calls[t+1:]))
                hold[j,:,t+1:]=z[j,:,t:t+1]
                break
    scores=np.zeros(4)
    for m in (1,2,3):
        cut=ids[:m*r]
        for e in (0,-1):
            assert (np.bincount(p[cut,e])==m).all()
        for data in (hold,z):
            for b in range(4):
                for j in range(h):
                    for l in range(2):
                        v=data[:,b,j,l]
                        scores[b]+=m*((v[cut].mean()-v.mean())/max(.15,v.std()))**2
    np.testing.assert_allclose(np.sqrt(scores/(12*h)),Ref.window_block_errors(z,ids),atol=1e-13,rtol=0)
print(len(panel),'valid panels;',len(panel[::7]),'full cross-checks;',nlocked,'early stops;',changed,'changed again')
# Test endpoint conservation on simple and parallel edges, including largest R.
for r,d in [(2,128),(4,4),(9,7),(31,6),(64,4)]:
    p=suite.balanced_paths(rng,r,d)
    obs=rng.integers(0,4,(r,7),dtype=np.int8)
    pos=np.column_stack([np.arange(7),np.zeros(7)]).astype('i4')
    _,_,_,ids=pipeline.evaluate(obs,pos,p,np.array([1]),3*r)
    assert verify.coverage(p,ids)
    assert len(set(ids))==3*r
print('boundary checks passed')
