import sys
sys.path[:0]=['/workspace','/tests']
from scans import *
from scipy.signal import lfilter
g=np.random.default_rng(221)
errors=[]
for k in range(12):
    seq=lambda x:x.swapaxes(0,1).reshape(-1,x.shape[-1])
    for a,x,d,c,H in exam(k):
        p=project(a,x)
        q=g.normal(size=p.shape)
        t=np.abs(np.vdot(linear(p,d),q)-np.vdot(p,linear(q,-d)))
        j=np.arange(len(c))
        mat=np.eye(len(c))*.56+np.eye(len(c),k=1)*.22+np.eye(len(c),k=-1)*.22
        diff=(np.eye(len(c),k=1)-np.eye(len(c),k=-1))*.5
        l=seq(p@mat.T+d[...,None]*(p@diff.T))
        f=seq(a['fluence'][...,None])
        s=seq(a['soft'][...,None])
        flux=f*(s*np.exp(-.036*l)+(1-s)*np.exp(-.018*l))
        if a['epoch']==0:
            history=flux
        else:
            history=np.concatenate((history,flux))
        total=history*(1-a['fraction'].sum())
        for r,w in zip(a['retention'],a['fraction']):
            mem=lfilter([1-r],[1,-r],history,axis=0,zi=np.full((1,len(c)),r))[0]
            total+=w*np.vstack((np.ones(len(c)),mem[:-1]))
        h=-np.log(total[-len(f):]/f)/.026+c/f
        err=np.max(abs(h-seq(H)))
        assert err<1e-10 and t<1e-9
        errors.append([err,t])
print('epochs',len(errors),'peak absolute readout and dot residuals',np.max(errors,0))
