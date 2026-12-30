"""Check the reference against a literal time-domain readout on fresh latent states."""
import sys
sys.path[:0]=['/workspace','/tests']
from phantom import generate
from Connect_gen import Inversion
import numpy as np
rng = np.random.default_rng(312001)
for i in range(24):
    _,s,clean,_ = generate(i)
    T,V = s['valid'].shape
    B = s['basis']
    net = s['network']
    np.testing.assert_array_equal(np.bincount(net),[18,32,34,22,21,33])
    for sign in [-1,1]:
        w = s['mix'] + (sign*s['slope'])[:,:,None]*np.array([-1.,1.,0.])
        assert w.min()>=0 and abs(w.sum(2)-1).max()<1e-14
    assert np.all(s['memory'][0]==0) and np.max(np.abs(s['memory']))<1
    assert np.linalg.eigvalsh(s['library']).min()>0
    op=Inversion(s)
    inputs=rng.normal(size=op.n)
    a,d=op.unpack(inputs)
    d[:]=np.tanh(d)
    transit=rng.uniform(0,s['span'],V)
    transit[:3]=[0,s['span'],1.]
    a[:,op.L]=transit-s['span']/2
    event=np.zeros((op.L,V))
    for j,h in enumerate(s['memory']):
        event[j]=h[net]*event[j-1]+np.sqrt(1-h[net]**2)*a[:,j]
    series=B@event
    read=np.empty_like(series)
    time=np.arange(T)
    for v in range(V):
        profile=np.interp(time-transit[v],time,series[:,v])
        read[:,v]=np.interp(time+s['shift'][v],time,profile)
    output=np.empty_like(series)
    hist=np.zeros(op.G)
    prev=np.zeros(op.G)
    for j in range(T):
        hist=s['decay']*hist+d[:,j]-prev
        prev=d[:,j]
        q=s['slope'][j]*d[s['packet'],j]
        w=s['mix'][j]+q[:,None]*np.array([-1.,1.,0.])
        output[j]=(w*read[j,s['index'][j]]).sum(1)+hist[s['packet']]*s['sensitivity']
    output+=s['nuisance']@a[:,op.L+1:].T
    deviation=np.max(abs(output-op.reset(inputs)))
    assert deviation<1e-10
    print(i,deviation)
