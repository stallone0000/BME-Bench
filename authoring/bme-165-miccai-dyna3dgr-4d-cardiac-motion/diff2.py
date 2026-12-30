import numpy as np, motion, native, phantom_suite as g
from pathlib import Path
lib=native.compile_grid()
ref=g.compile_ref_kernel(Path('/tests/ref_kernel.cpp'),Path('/tmp/ref.so'))
original=motion.fmin_l_bfgs_b
rng=np.random.default_rng(527)
def wrap(fun,x,**kw):
    out=original(fun,x,**kw)
    if not kw['args'][1]:
        return out
    start=0
    x=x+rng.normal(0,.05,len(x))
    for name,stop in zip(['a','b','leak','rf','ghost','A','lag','bulk'],[120,127,134,140,224,314,332,350]):
        delta=np.zeros_like(x)
        delta[start:stop]=rng.normal(size=stop-start)
        f=lambda x:fun(x,*kw['args'])
        exact=f(x)[1]@delta
        h=1e-6
        num=(f(x+h*delta)[0]-f(x-h*delta)[0])/(2*h)
        print(name,exact,num,abs(num-exact))
        start=stop
    return out
motion.fmin_l_bfgs_b=wrap
c,_=g._generate_one_sequence(ref,0,0)
motion.fit(c,lib)
