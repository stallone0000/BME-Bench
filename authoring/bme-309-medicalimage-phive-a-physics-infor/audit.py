import numpy as np
from core import L, N, TIME, P1, P2, SCALE, basis, spline_matrix
from interface import pack, decode
from metrics import metrics
from phantom import panel, PANELS
import torch
torch.set_num_threads(1)
for i in range(4):
    k=PANELS[i][0]
    args,(z,parts)=panel(8012+i,PANELS[i],side=6)
    # Independent direct Fourier matrix without either FFT implementation.
    mat=np.exp(-2j*np.pi*(np.arange(P1,P2)-N//2)[:,None]*np.arange(N)/N)
    f,d,p=z[:,-3:].T
    factor=np.exp((-2j*np.pi*f-d)[:,None]*TIME+1j*p[:,None])
    for j,sl in enumerate((slice(0,7),slice(7,8))):
        signal=z[:,sl]@basis()[:,sl].T*factor
        assert np.allclose((signal@mat.T).real,parts[j],atol=1e-9,rtol=0)
    assert np.allclose(z[:,8:8+k]@spline_matrix(k).T,parts[2])
    lv=np.log(np.full((len(z),7),.04))
    packed=pack([(1.,k,z,lv)],len(z))
    sc=metrics(packed,(z,parts),args[3])
    assert (sc[:5]<1e-12).all()
    assert np.isclose(sc[-1],.2*(np.sqrt(2)-1)/np.sqrt(np.pi)*np.mean(1/SCALE))
    z2=z.copy()
    z2[:,0]+=.1
    avg,sd,*_=decode(pack([(.25,k,z,lv),(.75,k,z2,lv)],len(z)))
    assert np.allclose(avg[:,0],z[:,0]+.075)
    assert np.allclose(sd[:,0]**2,.04+.25*.75*.01)
    for col,x in ((0,0),(7,-1),(22,np.inf),(21,111),(4,np.nan)):
        bad=z.copy()
        bad[:,col]=x
        try: pack([(1.,k,bad,lv)],len(z))
        except ValueError: pass
        else: raise ValueError('invalid member accepted')
print('DFT, K, ensembles, truth metrics and invalid-member checks passed')
