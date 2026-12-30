"""Independent sensor-domain check of joint posterior and event Bayes factors."""
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from verify import generate_regime_from_spec,REGIME_SPECS
from inverse import PAIR,terms,integrate,interaction
p,e,z=generate_regime_from_spec(REGIME_SPECS[1],N=3)
assert np.allclose(p['pair_transition'].sum(2),1.)
for j in range(6):
    assert np.allclose(p['pair_transition'][:,:,PAIR[:,0]==j].sum(2),p['transition'][:,PAIR[:,0],j])
p['live'][:2]=False
p['live'][:2,0]=True
fs=[terms(p,r) for r in range(2)]
ix=np.array([[0,14],[7,3],[11,26],[23,27],[12,3]])
paths=np.broadcast_to(ix,(3,*ix.shape))
base=sum(f[-1][:,ix[:,i]] for i,f in enumerate(fs))
ll,mu=integrate(fs,paths,base)
two=interaction(*fs)[:,ix[:,0],ix[:,1]]+base
assert np.max(abs(ll-two))<1e-8
# Build the full sensor covariance by directly propagating unit drives.
T=p['eeg'].shape[-1]
K=p['cov'][0,0]*p['rho']**np.abs(np.subtract.outer(np.arange(T),np.arange(T)))/(1-p['rho']**2)
measure=p['eeg'][:2,:,0].transpose(0,2,1).reshape(2*T,3)
scores=[]
for k,pair in enumerate(ix):
    W=[]
    Bs=[]
    corrected=measure.astype(float)
    for r,(a,b) in enumerate(PAIR[pair]):
        history=np.zeros((48,8))
        op=np.zeros((48,T))
        for j in range(6):
            sl=slice(40+j*p['isi'],240+j*p['isi'])
            u=np.eye(48).reshape(48,6,8)[:,j]*p['polarity'][r,j]
            op[:,sl]+=(u-p['depth']*history)@p['h'][:,0,:]*p['gain'][r,0]
            history=p['decay']*history+u
            if j==a:
                corrected[r*T:(r+1)*T][sl]-=p['gain'][r,0]*p['attention'][0,:,None]
        B=op.reshape(6,8,T)[[a,b]].reshape(16,T)*np.sqrt(1-p['scatter']**2)
        U=p['nuisance'][r,:,0]
        W.append(K+U.T@U+op.T@op-B.T@B)
        Bs.append(B)
    D=np.hstack(Bs)
    cf=cho_factor(block_diag(*W)+D.T@D)
    sol=cho_solve(cf,corrected)
    error=np.abs(mu[:,k]-(D[:8]@sol).T).max()
    assert error<1e-7,error
    scores.append(-np.log(np.diag(cf[0])).sum()-.5*(corrected*sol).sum(0))
diff=np.array(scores).T-ll
print('Max centered joint log likelihood difference',np.abs(diff-diff[:,:1]).max())
assert np.abs(diff-diff[:,:1]).max()<1e-7
print('Sensor-domain posterior, interaction and pair law checks passed')
