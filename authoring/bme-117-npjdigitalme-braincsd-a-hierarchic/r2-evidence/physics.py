"""Private consistency tests against independently evaluated recurrences."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
from phantom import sample, correlations
from Connect_gen import Inversion
rng=np.random.default_rng(95023)
def check(i):
    s,raw,y,clean,single,pop=sample(i)
    op=Inversion(s)
    x=rng.uniform(-.33,.33,op.n)
    a,m,p=op.unpack(x)
    a[:,60] = .09
    z=np.zeros((60,160))
    for j,h in enumerate(s['memory'][:,s['network']]):
        z[j]=h*z[j-1]+np.sqrt(1-h*h)*a[:,j]
    series=s['basis']@z
    v=np.arange(160)
    t=np.arange(200)
    f=np.zeros_like(y)
    for j in v:
        u=np.interp(t-a[j,60]-.5*s['span'],t,series[:,j])
        f[:,j]=np.interp(t+s['shift'][j],t,u)
    state=np.zeros(160)
    spin=np.zeros(5)
    prev=np.zeros(5)
    pred=s['nuisance']@a[:,61:].T
    for j in t:
        spin=s['decay']*spin+m[:,j]-prev
        prev=m[:,j]
        r=spin[s['packet']]
        local=p[s['region'],j]
        transfer=f[j]*(s['diversion']+s['swing']*np.tanh(local))
        delivered=f[j]-transfer+s['response']*local
        delivered[s['drain']]+=state*(1-s['storage'])
        state*=s['storage']
        state+=transfer
        w=s['mix'][j].copy()
        q=prev[s['packet']]*s['slope'][j]
        w[:,0]-=q
        w[:,1]+=q
        pred[j]+=r*s['sensitivity']+np.exp(-s['saturation']*r*r)*(w*delivered[s['index'][j]]).sum(1)
    forward=np.max(abs(pred-op.reset(x)))
    dx=rng.normal(size=op.n)
    g=rng.normal(size=y.shape)
    jac=op.forward(dx)
    adj=abs(np.sum(jac*g)-dx@op.adjoint(g))
    h=1e-6
    diff=np.max(abs(jac-(op.reset(x+dx*h)-op.reset(x-dx*h))/(2*h)))
    fc=np.max(abs(single-np.array([np.corrcoef(a.T) for a in [clean,*np.split(clean,5)]])))
    print(i,'forward',forward,'adjoint',adj,'derivative',diff,'pearson',fc)
    assert max(fc,forward)<1e-12 and adj<1e-10 and diff<1e-7
for i in range(0,30,5):
    check(i)
