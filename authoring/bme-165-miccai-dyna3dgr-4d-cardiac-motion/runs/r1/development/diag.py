import numpy as np, time, generator as gen, native, motion, sys
start=time.time()
lib=native.compile_grid()
def rms(x):
    return np.mean(x*x)**.5
for sp in gen.SUITE_SPECS[::int(sys.argv[1])]:
 c,y=gen.generate_sequence(sp,lambda *x: native.render(lib,*x))
 motion.y=y
 d,s,a=motion.fit(c,lib)
 du=c['weights']@d-y['U_true']
 df=np.exp(c['weights']@np.log(s))-y['F_true']
 dj=gen.compute_jacobian_det(c['spatial'],d)-y['J_true']
 imgs=np.stack([native.render(lib,c['cine'].shape[1:],c['spacing'],gen.records(c,dt,st,a)) for dt,st in zip(d,s)])
 print(sp['name'],*[round(x,7) for x in (rms(du[1:])*3**.5,rms(df[1:]),rms(dj[1:]),rms(imgs[1:]-y['V_true'][1:]),rms(np.diff(du,axis=0)/np.diff(c['time'])[:,None,None])*3**.5)],time.time()-start,flush=True)
