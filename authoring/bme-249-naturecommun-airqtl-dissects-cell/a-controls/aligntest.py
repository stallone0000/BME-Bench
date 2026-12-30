import sys
sys.path[:0]=['/tests','/workspace']
from hidden_cohorts import *
from kinship import _align,_summarize
for c in HIDDEN_COHORT_SPECS:
    y,g,n,q,t,cl,z=generate_cohort(c)
    d=c['D']
    split=n[:d].sum()
    a,sa=_summarize(y[:,:split],n[:d],q[:split])
    b,sb=_summarize(y[:,split:],n[d:],q[split:])
    i,j=_align(a,b,g)
    print(c['name'],*(np.mean((l-x)**2,axis=0).__gt__(.5).sum() for l,x in zip([a[:,i],b[:,j]],np.split(z,2,axis=1))),np.mean((np.c_[a[:,i],b[:,j]]-z)**2)**.5,flush=True)
