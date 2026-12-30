import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import torch
from run_verifier import score_window, _validate_modes, stream
from hidden_gen import generate_window,REGIMES, basis_hook_fields
from window import MaskedWindow
torch.set_grad_enabled(False)
torch.manual_seed(0)
torch.set_num_threads(2)
rng=np.random.default_rng(156784142)
for name,_,cue,cfg in REGIMES:
    w=generate_window(rng,cue,cfg)
    z=w['Z']
    vis=w['visible']
    a=w['fields']
    model=w['model']
    assert vis.sum(0).min()>=8
    np.testing.assert_array_equal(w['eeg'][~vis.repeat(20,1)],0)
    values=rng.normal(size=w['eeg'].shape)
    m=MaskedWindow().double()(torch.tensor(values[None]),torch.tensor(~vis.reshape(1,-1)))
    np.testing.assert_array_equal(m.numpy()[0],values*vis.repeat(20,1))
    np.testing.assert_allclose(basis_hook_fields(model,w['ch_idx'],w['reg_idx']),a,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(score_window(w,w['S'],w['D'],w['X']),0)
    delta=rng.normal(size=z.shape)
    err,mats=_validate_modes(z+delta,2000,a)
    assert not err
    losses=score_window(w,*mats)
    e=a@delta
    priority=.5+1/(1+np.exp(-8*(w['imp']-.5)))
    def low(x):
        return np.mean([np.mean(x[:,k:k+200],axis=1)**2 for k in range(0,2000,200)])
    def feature(x):
        return model(torch.tensor(x/100)[None,None],w['ch_idx'],w['reg_idx']).numpy()
    feats=[np.mean((feature(hat)-feature(w[what]))**2) for hat,what in zip(mats,'SDX')]
    expected=[np.mean(priority[:,None]*e**2),low(a[:,:4]@delta[:4]),low(a[:,4:]@delta[4:]),
              np.mean(np.diff(e)**2),np.mean(feats),np.mean((e[:,20::20]-e[:,19:-1:20])**2)]
    np.testing.assert_allclose(losses,expected,rtol=1e-12,atol=0)
    for change in [z.astype('f4'),z.T,z*0+1001,np.full_like(z,np.nan)]:
        assert _validate_modes(change,2000,a)[0]
    stream(w,1)
    # Independently build the entire forward matrix against the solution's
    # sparse cross-product implementation from a nontrivial boundary prior.
    i=np.flatnonzero(vis[:,1])
    tap=rng.uniform(size=(len(i),3))
    x=rng.normal(size=(len(i),20))
    weight=rng.uniform(.1,2,size=len(i))
    dyn=w['dynamics'][:,:,20:40]
    out,root=model._solve(model._system(dyn),i,x,tap,weight)
    n=198+len(a)
    v=np.eye(n)
    prior=v[np.r_[:18,198:n]]
    prec=np.linalg.inv(model._cov)
    left=prior.T@prec@prior
    right=prior.T@prec@model._mu
    for t in range(20):
        aa,bb,sd=np.column_stack((dyn[:,:,t],[1.85,-.855,.85]))
        ix=np.arange(9)+9*(t+2)
        ar=(v[ix]-aa[:,None]*v[ix-9]-bb[:,None]*v[ix-18])/sd[:,None]
        design=v[198+i]+sum(tap[:,k,None]*(model._h[i]@v[ix-9*k]) for k in range(3))
        left+=ar.T@ar+design.T@(weight[:,None]*design)
        right+=design.T@(weight*x[:,t])
    np.testing.assert_allclose(out,np.linalg.solve(left,right),rtol=0,atol=1e-7)
    np.testing.assert_allclose(np.linalg.inv(left)[180:,180:],
             np.linalg.inv(np.tril(root)@np.tril(root).T),atol=1e-7,rtol=0)
    print(name, 'OK')
print('12/12 passed: mask, hook, truth, independent six losses, invalid outputs, direct design and posterior')
