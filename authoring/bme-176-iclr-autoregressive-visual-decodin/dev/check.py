"""Independent dense observed covariance validation, including optical samples."""
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from verify import stream, build_six_regime_configs
from inverse import PAIR,terms,integrate,schedule
frames=stream(dict(build_six_regime_configs()[2],N=3))
p4,p,labels=frames
for key in ("gain","pickup","diode","eeg"):
    assert not p4[key][4:].any() and np.array_equal(p4[key][:4],p[key][:4])
    assert p4[key].base is None and not np.shares_memory(p4[key],p[key])
p['live'][:2]=False
p['live'][:2,0]=True
fs=[terms(p,r) for r in range(2)]
ix=np.array([[0,14],[7,33],[11,26],[23,57],[12,3]])
paths=np.broadcast_to(ix,(3,*ix.shape))
ll,mu=integrate(fs,paths,np.zeros((3,len(ix))))
start,tr=schedule(p)
assert np.isclose(np.exp(start).sum(),1.)
assert np.allclose(np.exp(tr).sum(-1),1.)
assert np.allclose(np.exp(tr[:,:30,30:]),p['flip']*p['pair_transition'])
T=p['eeg'].shape[-1]
K=p['cov'][0,0]*p['rho']**np.abs(np.subtract.outer(np.arange(T),np.arange(T)))/(1-p['rho']**2)
measure=np.vstack([p['eeg'][:2,:,0].transpose(0,2,1).reshape(2*T,3),p['diode'][:2]])
scores=[]
errors=[]
for k,pair in enumerate(ix):
    W=[]
    Bs=[]
    corrected=measure.astype(float)
    for r,(a,b) in enumerate(PAIR[pair%30]):
        sign=1 if pair[r]<30 else -1
        corrected[2*T+r]-=sign
        history=np.zeros((48,8))
        op=np.zeros((48,T))
        for j in range(6):
            sl=slice(40+j*p['isi'],240+j*p['isi'])
            u=np.eye(48).reshape(48,6,8)[:,j]*p['polarity'][r,j]*sign
            op[:,sl]+=(u-p['depth']*history)@p['h'][:,0,:]*p['gain'][r,0]
            history=p['decay']*history+u
            if j==a:
                corrected[r*T:(r+1)*T][sl]-=p['gain'][r,0]*p['attention'][0,:,None]
        B=op.reshape(6,8,T)[[a,b]].reshape(16,T)*np.sqrt(1-p['scatter']**2)
        U=p['nuisance'][r,:,0]
        W.append(K+U.T@U+op.T@op-B.T@B)
        Bs.append(np.vstack([B,p['pickup'][r,:,0]]))
    D=np.hstack(Bs+[np.vstack([np.zeros((16,2)),p['mixing'][:2].T])])
    cf=cho_factor(block_diag(*W,p['sigma']**2*np.eye(2))+D.T@D)
    sol=cho_solve(cf,corrected)
    errors.append(np.abs(mu[:,k]-(D[:8]@sol).T).max())
    scores.append(-np.log(np.diag(cf[0])).sum()-.5*(corrected*sol).sum(0))
diff=np.array(scores).T-ll
print('Max centered joint log likelihood difference',np.abs(diff-diff[:,:1]).max())
print('Max absolute conditional mean error',max(errors))
assert np.abs(diff-diff[:,:1]).max()<1e-7 and max(errors)<1e-7
print('Sensor-domain posterior and phase transition checks passed')
