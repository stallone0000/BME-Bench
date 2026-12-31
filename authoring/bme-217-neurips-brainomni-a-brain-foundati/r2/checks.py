from run import run, RVQ
from scipy.fft import dct, rfft
import torch
import numpy as np
import generator as g
import verifier as v
from pathlib import Path

table=Path('CONTRACT.md').read_text().split('| Error per recording |')[1].split('\n')[2:7]
for k,row in zip(v.METRICS,table,strict=True):
    assert list(map(float,row.split('|')[2:-1]))==[v.POOLED_LIMITS[k]]+[l[k] for l in v.CEILINGS.values()]
print("All 25 contract limits agree")
for i,spec in enumerate(g.REGIME_SPECS):
    rec=g._synthesize_recording(np.random.default_rng(8284501+i),spec,str(i))
    p=rec['p']
    z,w=run(p)
    L,J,H=[rec["truth"][k] for k in ('L','J','H')]
    np.testing.assert_array_equal(L,p['L'])
    assert not p['jac'][:,p['kind']==0].any()
    for k in range(3):
        np.testing.assert_allclose(p['jac'][:,p['kind']==k].sum(1),0,atol=1e-12)
    np.testing.assert_allclose(np.mean(p['aux']**2,axis=1),1,atol=1e-13)
    heads = np.exp(p['query'].reshape(64,2,17)/np.sqrt(17))
    heads /= heads.sum(axis=-1,keepdims=True)
    np.testing.assert_allclose(L,(heads[:,0,:16]-heads[:,1,:16])*p['gain'][:,None],atol=1e-13)
    assert abs(dct(z,norm="ortho")[p['psd']==0]).max() < 1e-12
    def decode(count):
        q=np.zeros((16,64,8), np.float32)
        for j,gain in enumerate((1.6,.8,.4,.2)[:count]):
            byte=w[:,:,j,None]
            bits=(byte>>np.arange(8))&1
            q+=((2*bits-1)*(byte>=0)).astype(np.float32)*np.float32(gain)
        return q.reshape(16,-1).astype(float)
    Q,Q0=decode(4),decode(2)
    np.testing.assert_array_equal(Q,RVQ().decode(torch.from_numpy(w)).double().numpy())
    m=v.compute_metrics(p,rec['truth'],z,w,RVQ())
    P,Y=L@Q,L@J
    win=torch.hamming_window(512).numpy()
    F=lambda x: np.abs(rfft(x*win,norm="ortho"))
    sl=slice(int(p['start']),int(p['start'])+128)
    diff=np.array([L[x]-L[y] for x,y in p['pairs']])
    D=diff/np.linalg.norm(diff,axis=1)[:,None]
    check=[np.sqrt((np.mean((z-J)**2)+np.mean(((L@z-Y)[H])**2))/2),
           np.mean(abs(P-Y)), np.mean(abs(F(P)-F(Y))),
           np.mean(abs(D@(Q-J)[:,sl])),np.mean(abs(D@(Q0-J)))]
    np.testing.assert_allclose([m[k] for k in v.METRICS],check,rtol=0,atol=1e-12)
    assert not v.check_hard_limits(p,dict(status='ok',z=z,words=w))
    print(spec['name'], 'bytes', (w[:,:,2:]>=0).sum(), 'budget',int(p['budget']), 'peak', np.abs(z).max())
print('Calibration, DCT support, packet decoding and five scores verified')
for mode in ['budget','prefix','missing-base','overflow','negative','dtype','shape','nan','peak']:
    a=z.copy()
    b=w.copy()
    if mode=='budget': b[:]=0
    if mode=='prefix': b[0,0,2:]=[-1,0]
    if mode=='missing-base': b[0,0,0]=-1
    if mode=='overflow': b[0,0,0]=256
    if mode=='negative': b[0,0,2]=-2
    if mode=='dtype': b=b.astype(float)
    if mode=='shape': b=b[:15]
    if mode=='nan': a[0,0]=np.nan
    if mode=='peak': a[0,0]=10.01
    assert v.check_hard_limits(p,dict(status='ok',z=a,words=b)), mode
    print(mode,'rejected')
