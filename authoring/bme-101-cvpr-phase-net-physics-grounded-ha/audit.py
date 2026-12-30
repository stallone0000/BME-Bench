from camera import recording, rows, np, limits
from core import Readout
import torch

def calibration(F, a, ok):
    # Remove the arbitrary common value separately at each exposure.
    # The other 130 columns must survive this projection independently.
    time, y, x = np.nonzero(ok)
    site = y*8+x
    red, _, blue = (-np.log(F[ok][:,:3]/F[ok][:,3:6])).T
    phase = 2*np.pi*(1.18*time/30 + (x-y)/7)
    design = np.zeros((len(time),130))
    rows = np.arange(len(time))
    design[rows,site] = (red+blue)/.064
    design[rows,site+64] = (red-blue)/.038
    design[:,-2:] = np.c_[np.sin(phase), np.cos(phase)]
    truth = a[ok]
    coef = np.linalg.solve(design.T@design, design.T@truth)
    residual = np.max(np.abs(design@coef-truth))
    assert residual < 1e-10
    assert abs(np.linalg.norm(coef[-2:])-.056) < 1e-10
    assert np.all((coef[:64]>=.35*.38)&(coef[:64]<=1.38*.72))
    assert np.max(abs(coef[64:128]))<=1.38*.78
    n = len(np.unique(time))
    centered = design.reshape(n,-1,130)
    centered -= centered.mean(axis=1,keepdims=True)
    ev = np.linalg.eigvalsh(design.T@design)
    assert ev[0] > 1e-9 * ev[-1]
    return np.sqrt(ev[0]/ev[-1]), residual

print('row rep blackouts H relative_min_singular_value max_leakage_residual')
for row,i in enumerate(range(len(rows)),1):
    for j in range(4):
        F,a,z,b,mask = recording(i,j)
        a = a.reshape(840,8,8)
        g = ~(F[...,0]>0).any((1,2))
        assert F.shape == (840,8,8,8)
        ok = F[...,0] != 0
        assert np.all((F[...,:3]>0)==ok[...,None])
        assert np.all(F[...,3:]>0)
        assert F[...,6].min()>=.002 and F[...,6].max()<=.008
        assert F[...,7].min()>=.1 and F[...,7].max()<=1.6
        assert ok[~g].sum(axis=(1,2)).min()>=32 and not ok[g].any()
        assert not g[:120].any() and not g[834:].any()
        assert np.count_nonzero(g[1:] & ~g[:-1]) == 4
        assert np.all(ok[~g].sum((1,2)) == 64-rows[i][2])
        rank_ratio, residual = calibration(F,a,ok)
        live = ~g
        live[:120] = live[834:] = False
        ordered = np.sort(np.where(ok,abs(a),np.inf)[live].reshape(-1,64))
        H = np.sqrt(np.mean(ordered[:,:7]**2))
        assert np.array_equal(mask,live) and H<=.60*min(limits[i,0],limits[-1,0])
        print(row,j,g.sum(),H,rank_ratio,residual)
        assert np.convolve(g.astype(int),np.ones(31),'valid').max()<=30
        assert np.all(abs(z)<3) and b[29:].min()>=45 and b.max()<=150
        D = -np.log(F[ok][:,:3]/F[ok][:,3:6])
        Y = (D[:,1]-.5*(D[:,0]+D[:,2]))/F[ok][:,6]
        noise = (Y-a[ok]-np.broadcast_to(z[:,None,None],ok.shape)[ok])/F[ok][:,7]
        assert abs(noise.mean())<.03 and abs(noise.std()-1)<.03
print('48 recordings passed camera domain and calibrated-noise checks')
torch.manual_seed(839)
op=Readout().double()
with torch.no_grad():
    torch.manual_seed(85)
    check=Readout().double()
f = torch.tensor(F)
l = torch.randn(840,8,8,dtype=torch.float64)*.3
features,w=op(f,l)
for n in (1,2,25,140,181,423,680,840):
    r,s=check(f[:n],l[:n])
    torch.testing.assert_close(features[:n],r,rtol=0,atol=1e-12)
    torch.testing.assert_close(w[:n],s,rtol=0,atol=1e-12)
# Recompute full firmware with independent numpy expressions.
mask = np.where(ok,np.exp(l.numpy()),0.)
mask /= np.maximum(1.e-10,mask.sum((1,2),keepdims=True))
val = np.zeros_like(mask)
val[ok]=Y
x = (val*mask).sum((1,2))
spread = np.sqrt(np.maximum(0,(val**2*mask).sum((1,2))-x**2))
signal=np.c_[x,np.diff(x,prepend=x[0])]

padded = np.pad(signal,((2,0),(0,0)))
fir = padded[:-2]*.125+padded[1:-1]*.25-signal*.375
gated = signal + 16*np.tanh(fir/16)/(1+np.exp(-.5-1.5*spread[:,None]))
np.testing.assert_allclose(np.c_[gated,spread,~g],features.numpy(),rtol=0,atol=1.e-11)
np.testing.assert_allclose(mask,w.numpy(),rtol=0,atol=1.e-12)
print('Prefix invariance, initialization and independent electronic readout passed')
