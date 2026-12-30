import numpy as np
import torch
from run import run, RVQ
from losses import get_time_loss, get_frequency_domain_loss
from scipy.fft import dct
import grade

torch.set_num_threads(2)
for i in [3,6,8,12]:
    p,L,J,H = grade.synthesize_recording(grade.REGIMES[i], 931519+i)
    z,w = run(p)
    assert grade.validate_outputs(z,w,p['budget'])[0]
    np.testing.assert_allclose(p['L'],L,atol=1e-13)
    heads = np.exp(p['query'].reshape(64,2,17)/np.sqrt(17))
    heads /= heads.sum(axis=-1,keepdims=True)
    np.testing.assert_allclose(L,(heads[:,0,:16]-heads[:,1,:16])*p['gain'][:,None],atol=1e-13)
    assert abs(dct(z,norm="ortho")[p['psd']==0]).max() < 1e-12
    Q=RVQ().decode(torch.from_numpy(w)).double().numpy()
    signs=2*((w[...,None] >> np.arange(8))&1)-1
    manual=(signs*(w[...,None]>=0)*np.array([1.6,.8,.4,.2])[:,None]).sum(axis=2).reshape(16,512)
    np.testing.assert_allclose(Q,manual,atol=4e-7)
    m=grade.compute_metrics(z,w,J,L,H)
    P,Y=[torch.from_numpy(L@a)[None,:,None,:] for a in (Q,J)]
    np.testing.assert_allclose([m[k] for k in ['mae_p','mae_f','mae_d']],
        [get_time_loss(P,Y),get_frequency_domain_loss(P,Y)[0],get_time_loss(P.diff(dim=-1),Y.diff(dim=-1))],atol=1e-12)
    print(i+1, 'bytes', (w[:,:,2:]>=0).sum(), 'budget',int(p['budget']), 'peak', np.abs(z).max())
print('Calibration, DCT support, packet decoding and upstream loss parity verified')
for mode in ['budget','prefix','missing-base','overflow','negative','dtype','shape','nan','peak']:
    a=z.copy()
    b=w.copy()
    if mode=='budget': b[:]=0
    if mode=='prefix': b[0,0,2:]=[-1,0]
    if mode=='missing-base': b[0,0,1]=-1
    if mode=='overflow': b[0,0,0]=256
    if mode=='negative': b[0,0,2]=-2
    if mode=='dtype': b=b.astype(float)
    if mode=='shape': b=b[:15]
    if mode=='nan': a[0,0]=np.nan
    if mode=='peak': a[0,0]=10.01
    assert not grade.validate_outputs(a,b,p['budget'])[0], mode
    print(mode,'rejected')
