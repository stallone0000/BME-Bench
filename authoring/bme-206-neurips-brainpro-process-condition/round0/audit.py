"""Small independent checks for the paired operator and scoring conventions."""
import sys
sys.path[:0]=['/workspace','/tests']
from phantom import sample,REGIMES
from metrics import check
from window import MaskedWindow
import numpy as np
import torch
torch.set_grad_enabled(False)
torch.manual_seed(0)
rng=np.random.default_rng(82347)
for i in range(len(REGIMES)):
    args,truth=sample(993117,i,0)
    eeg,vis,a,dynamics,sigma=args
    z,index,region,prior,model=truth
    np.testing.assert_array_equal(eeg[~vis.repeat(20,1)],0)
    values=rng.normal(size=eeg.shape)
    m=MaskedWindow().double()(torch.tensor(values[None]),torch.tensor(~vis.reshape(1,-1)))
    np.testing.assert_array_equal(m.numpy()[0],values*vis.repeat(20,1))
    fine=model.fine_grade_spatial_filters.numpy()[index.numpy()-1]
    finite=region.numpy()>0
    g=region.numpy()[finite]
    grouped=np.zeros_like(fine)
    grouped[finite]=model.coarse_grade_spatial_filters.numpy()[g-1]/np.bincount(g)[g,None]
    np.testing.assert_allclose(fine+grouped,a,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(check(z,args,truth),0)
    delta=rng.normal(size=z.shape)
    losses=check(z+delta,args,truth)
    e=a@delta
    w=0.5+1/(1+np.exp(-8*(prior.numpy()-.5)))
    other=[np.mean(w[:,None]*e**2),np.mean((a[:,:4]@delta[:4])**2),
              np.mean((a[:,4:]@delta[4:])**2),np.mean(np.diff(e)**2)]
    np.testing.assert_allclose(losses[:4],other,rtol=1e-12,atol=0)
    assert losses[-1]>0
    for change in [z.astype('f4'),z.T,z*0+1001,np.full_like(z,np.nan)]:
        try:
            check(change,args,truth)
        except ValueError:
            continue
        raise AssertionError('bad result accepted')
print('12/12 independent packet, map, truth, perturbed loss and invalid buffer tests passed')
