import numpy as np
import scipy.optimize as opt
import sys
sys.path[:0] = ['/strong','/tests','/workspace']
from leapCT import CTReconstructor
from scans import examination,readout
from types import SimpleNamespace
rng = np.random.default_rng(413)
def inspect(cost,x,**kwargs):
    v = x + rng.normal(size=x.shape)*.01
    loss,grad = cost(v)
    for sl in (slice(0,nx),slice(nx,-B),slice(-B,None)):
        u = np.zeros_like(v)
        u[sl] = rng.normal(size=v[sl].shape)
        u /= np.linalg.norm(u)
        step = 1e-5
        diff = (cost(v+step*u)[0]-cost(v-step*u)[0])/(2*step)
        err = abs(diff-grad@u)/max(1.,abs(diff))
        errors.append(err)
        assert err<2e-5,err
    return SimpleNamespace(x=x)
opt.minimize = inspect
errors,info,forward = [],[],[]
for g in range(4):
    for k in range(3):
        for q,X,D,C,H in examination(g,k):
            B = C.size
            nx = X.size
            if not q['epoch']:
                state = np.ones((2,B))
                ref,flat = np.zeros_like(X),np.zeros_like(C)
            q.update(memory=state.copy(),reference=ref,flat=flat)
            m = CTReconstructor(q)
            m.d = D
            lines = m.A(X)
            measured = np.zeros_like(H)
            for j in range(lines.shape[1]):
                for i in range(2):
                    I,a = q['fluence'][i,j],q['soft'][i,j]
                    p = I*np.exp(-.018*lines[i,j])*(1-a+a*np.exp(-.018*lines[i,j]))
                    F = p+np.sum(q['fraction'][:,None]*(state-p),axis=0)
                    measured[i,j] = np.log(I/F)/.026+C/I
                    state += (1-q['retention'][:,None])*(p-state)
            forward.append(abs(H-measured).max())
            assert forward[-1]<1e-12
            ref,flat = X,C
            m = CTReconstructor(q)
            for stage in range(4):
                m.apply_data_consistency(X,stage)
print('Maximum pulse discrepancy',max(forward),'Maximum scaled gradient discrepancy',max(errors),'directions',len(errors))
