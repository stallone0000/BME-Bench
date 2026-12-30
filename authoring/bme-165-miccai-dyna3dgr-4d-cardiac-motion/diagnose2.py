from pathlib import Path
import phantom_suite as g, numpy as np, motion, native, sys, time
ref=g.compile_ref_kernel(Path('/tests/ref_kernel.cpp'),Path('/tmp/ref.so'))
lib=native.compile_grid()
original=motion.fmin_l_bfgs_b
def wrap(f,x,**kw):
    start=time.monotonic()
    out=original(f,x,**kw)
    xx=out[0]
    N,T=120,7
    print(round(time.monotonic()-start,2),out[2]['nit'],round(out[1],4),out[2]['task'],np.round([np.linalg.norm(xx[N:N+T]*.013-truth['b']), np.linalg.norm(xx[N+T:N+2*T]*.012-truth['leak']),np.linalg.norm(xx[N+2*T:N+3*T-1]*.046-truth['drive'])],5))
    return out
motion.fmin_l_bfgs_b=wrap
for i in map(int,sys.argv[1:]):
    c,truth=g._generate_one_sequence(ref,i//6,i%6)
    y=motion.fit(c,lib)
    print(i,np.round(list(g.compute_sequence_metrics(c['time'],*g.render_equilibrium_series(ref,c,*y)[:4],*[truth[k] for k in ('U','F','J','V')]).values()),7))
