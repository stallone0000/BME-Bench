"""Private independent forward, loss and posterior algebra checks."""
import sys,inspect
sys.path[:0]=['/workspace','/tests']
import grade as g
import numpy as np
import torch
from channels import predefined_channels
from spatial import SpatialLearner
from window import layout,select
torch.set_grad_enabled(False)
rng=np.random.default_rng(128226)
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-10)
# Trace the latent values only in this independent simulator copy.
code=inspect.getsource(g.generate_session).replace('    rebound = np.zeros(3)','    drives=[]\n    rebound = np.zeros(3)').replace('        strain[:,j] = L @ kick','        drives.append((kick,rebound))\n        strain[:,j] = L @ kick').replace('    return {\n','    return locals(), {\n')
env=vars(g).copy()
exec(code,env)
for i,spec in enumerate(g._build_regime_specs()):
    args=(spec,9193208+i,SpatialLearner,layout,select,predefined_channels,g._build_scalp_coords(predefined_channels))
    sim,sess=env['generate_session'](*args)
    close(sess['eeg'],g.generate_session(*args)['eeg'])
    x=sess['X']
    a=sess['A']
    c=len(a)
    neg,frac,rate,L,P,sd=sess['front_end']
    q=np.sin(np.pi*np.minimum(np.arange(20),17)/17)**2
    q[17:]=0
    assert sess['visible'].sum(0).min()>=8
    assert not sess['eeg'][~sess['visible'].repeat(20,1)].any()
    y=np.zeros((c,2002))
    offsets=[]
    shocks=[]
    for j,(drive,h) in enumerate(sim['drives']):
        if j==0: close(h,0)
        else: shocks.extend(h-.48*sim['drives'][j-1][1]-sim['drives'][j-1][0])
        start=20*j
        sl=slice(start,start+20)
        y[:,sl]=x[:,sl]+np.outer(P@h,q)
        assert sorted(neg[j])==list(range(c)) and (neg[j]!=np.arange(c)).all()
        # Re-evaluate the formula without the simulator's gather or time padding.
        w=y[:,sl]-frac[j,:,None]*y[neg[j],sl]+sim['r'][sl]
        if j<99:
            offsets.extend(sim['b'][:,j+1]-sim['b'][:,j]+rate[j]*(sim['b'][:,j]+w.mean(1)))
        for k in (0,1,c-1):
            d=sim['d'][k,j]
            def u(t):
                return (y[k,t]-frac[j,k]*y[neg[j,k],t]+(sim['r'][t] if t>=0 else 0.)
                        +22*np.cos(np.pi*t/2)+18*np.sin(.8*np.pi*t))
            interp=np.interp(np.arange(20)-d,np.arange(-2,20),[u(start+n) for n in range(-2,20)])
            v=sim['g'][k,j]*(interp+sim['b'][k,j]+(L[k]@drive)*np.exp(-np.arange(20)/8))
            close(v,sim['V'][k,sl])
    assert .45<np.std(shocks)<.65
    assert abs(np.std(offsets)-sim['sigma_b'])<.05
    z=sess['Z']
    assert not any(g.score_session(sess,z).values())
    delta=rng.normal(size=z.shape)
    es=a[:,:4]@delta[:4]
    ed=a[:,4:]@delta[4:]
    e=es+ed
    w=.5+1/(1+np.exp(-8*(sess['importance']-.5)))
    low=np.mean([branch[:,j:j+80].mean(1)**2 for branch in [es,ed] for j in range(0,2000,80)])
    response=np.linalg.lstsq(np.stack([np.ones(20),q],axis=1),ed.reshape(-1,20).T,rcond=None)[0][1]
    model=sess['ref_model']
    def feature(v):
        return model(torch.tensor(v/100)[None,None],sess['index'],sess['region']).numpy()
    feat=np.mean([(feature(sess[key]+err)-feature(sess[key]))**2 for key,err in zip('SDX',(es,ed,e))])
    vals=[np.mean(w[:,None]*e**2),low,np.mean(response**2),np.mean(np.diff(e)**2),feat,np.mean(np.diff(e)[:,19::20]**2)]
    close(list(g.score_session(sess,z+delta).values()),vals)
    # Explicit design on a nontrivial posterior, including fractional lag changes.
    fields=model.adjoint(sess['index'],sess['region'])
    for j in range(3):
        model.front_end=(neg[j],frac[j],rate[j],L,P,sd[j])
        sl=slice(20*j,20*j+20)
        model.recover(sess['eeg'][:,sl],sess['visible'][:,j:j+1],fields,sess['dynamics'][:,:,sl],sess['sigma'])
    j=3
    model.front_end=(neg[j],frac[j],rate[j],L,P,sd[j])
    H=np.c_[a-frac[j,:,None]*a[neg[j]],np.ones(c)]
    model._h=H
    B=P-frac[j,:,None]*P[neg[j]]
    model._polar=B
    rows=np.flatnonzero(sess['visible'][:,j])
    tap=rng.uniform(size=(len(rows),3))
    gain=tap.sum(1)
    wt=rng.uniform(.1,2,size=len(rows))
    target=rng.normal(size=(len(rows),20))
    dyn=sess['dynamics'][:,:,60:80]
    sol,root=model._solve(model._system(dyn),rows,target,tap,wt)
    v=np.eye(len(sol))
    prior=v[np.r_[:18,198:201+c]]
    pr=np.linalg.inv(model._cov)
    mat=prior.T@pr@prior+v[-3:].T@v[-3:]/sd[j]**2
    rhs=prior.T@pr@model._mu
    W=[]
    for t in range(20):
        ar1,ar2,noise=np.c_[dyn[:,:,t],[1.85,-.855,.85]]
        u=np.arange(9)+9*(t+2)
        ar=(v[u]-ar1[:,None]*v[u-9]-ar2[:,None]*v[u-18])/noise[:,None]
        W.append(H@v[u]+q[t]*B@v[-6:-3])
        obs=gain[:,None]*(v[198+rows]+np.exp(-t/8)*(L[rows]@v[-3:]))
        for lag in range(3):
            obs+=tap[:,lag,None]*(H[rows]@v[u-lag*9]+q[t-lag]*(B[rows]@v[-6:-3]))
        mat+=ar.T@ar+obs.T@(wt[:,None]*obs)
        rhs+=obs.T@(wt*target[:,t])
    close(np.linalg.solve(mat,rhs),sol)
    model._advance(sol,root)
    step=np.vstack((v[180:198],(1-rate[j,:,None])*v[198:198+c]-rate[j,:,None]*np.mean(W,0),.48*v[-6:-3]+v[-3:]))
    close(step@sol,model._mu)
    close(step@np.linalg.inv(mat)@step.T+np.diag(np.r_[np.zeros(18),np.full(c,.79),np.full(3,.55)]**2),model._cov)
    print('PASS',spec['name'],'forward, masking, six losses, dense system, joint propagation')
