import itertools, sys, numpy as np
from scipy.special import softmax
from scipy.stats import norm,dirichlet,truncnorm
sys.path[:0]=['/workspace','/tests']
from core.models.model import ScoreModel
import grade,suite_gen
lib=grade.load_dp_lib('/tmp/reference.so')
_,items,_=suite_gen.generate_full_suite(149681,96)
rng=np.random.default_rng(53135)
err=np.zeros(4)
count=0
for rep,(_,_,scan,(o,q)) in enumerate(x for x in items if len(x[2]['obs'])==7):
    if rep==12:break
    c=dict(scan,obs=o,simplex=q,load=np.empty((7,0)),noise=np.empty((7,0,16)),standard=np.empty((7,0,16)))
    n=len(c['obs'])
    v=.009**float(c['time'])
    # Also test broad posteriors in the same geometries.
    if rep%3==0:
        c['time']=np.array(.05)
        v=.009**.05
        c['obs'][:]=.5
        c['simplex'][:]=1/13
    xy=np.concatenate([c['history'],c['xyz'][:,None]],1)[:,:,:n]
    a=np.array(list(itertools.permutations(range(n))))
    alpha=np.eye(13)[c['kinds'][:n]]*(1-v)+v/13
    logd=np.array([[dirichlet.logpdf(s,r) for r in alpha] for s in c['simplex']])
    score=[]
    events=[]
    for h,x in enumerate(xy):
        surv=np.ones(n)
        J=[]
        for y,duration in zip(x,c['dwell']):
            rates=norm.pdf(np.linalg.norm(y[:,None]-c['pocket'],axis=-1),loc=3.5)*np.sqrt(2*np.pi)
            lam=rates.sum(1)
            after=surv*np.exp(-duration*lam)
            J.append((surv-after)[:,None]*rates/lam[:,None])
            surv=after
        events.append(np.hstack(J))
        code=np.vstack([j.sum(1) for j in J]+[surv])
        distances=np.linalg.norm(np.diff(x[:,a],axis=2),axis=3)
        mean=np.average(distances**-6,axis=0,weights=c['dwell'])**(-1/6)
        score.append(np.log(c['prior'][h])+logd[np.arange(n),a].sum(1)
                     +norm.logpdf(c['obs'],(1-v)*x[-1,a]/c['scale'],np.sqrt(v)).sum((1,2))
                     +truncnorm.logpdf(c['restraint'],-2.5,2.5,loc=mean,scale=c['sd']).sum(1)
                     +np.log(.06+.7*code[c['readout'],a]).sum(1))
    w=softmax(score,axis=None)
    count+=w.size
    m=np.einsum('hs,sia->hia',w,np.eye(n)[a])
    b=np.einsum('s,sij->ij',w.sum(0),c['graph'][a[:,:,None],a[:,None,:]])
    rm,rb,_,jr,_=grade.compute_exact_reference(lib,c)
    ef=np.einsum('hia,ak,heap->ikep',rm,np.eye(13)[c['kinds'][:n]],jr).reshape(n,13,-1)
    ev=np.einsum('hia,heap->',rm,jr**2)-np.sum(ef**2)
    exact=dict(mass=rm,bonds=rb,muF=ef,varF=max(1e-8,ev))
    oracle=ScoreModel().reconstruct(c)
    for result in [oracle,exact]:
        err[:2]=np.maximum(err[:2],[abs(m-result['mass']).max(),abs(b-result['bonds']).max()])
    F=np.einsum('hs,hsid,sik->ikd',w,np.array(events)[:,a],np.eye(13)[c['kinds'][a]])
    err[2]=max(err[2],abs(exact['muF']-F).max())
    var=sum(np.sum(q[:,None,None]*((J[a]**2) - 2*J[a]*F[np.arange(n),c['kinds'][a]])) for q,J in zip(w,events)) + (F**2).sum()
    err[3]=max(err[3],abs(max(1e-8,var)-exact['varF']))
print('draws',count,'max abs mass bonds muF varF',err)
assert err.max()<1e-10
