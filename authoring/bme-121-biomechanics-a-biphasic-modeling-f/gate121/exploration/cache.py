from workloads import design
import workloads, wall, numpy as np
import ctypes as ct
lib=ct.CDLL('/tmp/ref.so')
lib.sweep.argtypes=wall._lib.sweep.argtypes
def forward(case,m,p):
    order=p.argsort()
    n=case['n']
    x=np.empty((len(p),n+5))
    assert lib.sweep(n,case['a0'],case['b0'],np.array(m,float),len(p),p[order],x)==0
    return x[order.argsort()]
src=open('fit.py').read().replace('return transfer(case,np.r_[ans.x[:7],mode])','return np.r_[ans.x[:7],mode]')
exec(src)
for seed in [813527,967143]:
    exec(open('/tests/workloads.py').read().replace('813527',str(seed)))
    for i in range(12):
        case,m=generate(i,forward)
        a=identify(case)
        print(seed,i,*a,flush=True)
