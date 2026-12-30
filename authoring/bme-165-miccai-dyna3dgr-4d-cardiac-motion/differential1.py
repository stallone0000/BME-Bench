"""Private derivative checks, including both optimization parameterizations."""
import inspect
import numpy as np
import native, motion, generator as gen
lib = native.compile_grid()
rng = np.random.default_rng(17294)
case,_ = gen.generate_sequence(gen.SUITE_SPECS[3],lambda *args: native.render(lib,*args))
D = case['cine'].shape[1:]
# Test the equilibrium record construction and prepared acquisition against
# an independent implementation using principal-coordinate precisions.
d = rng.normal(size=(7,24,3))
s = rng.normal(0,.04,d.shape)
s = np.exp(s-s.mean(2,keepdims=True))
a = case["peak"]
W,R = case["weights"],case["spatial"]
G = np.eye(3)+(d.transpose(0,2,1)[:,None]@R)
Q = (np.linalg.inv(G).swapaxes(-1,-2)@case['basis'])/(case['width']*np.exp(W@np.log(s)))[:,:,None]
P = Q@Q.swapaxes(-1,-2)
recs=np.stack([gen.records(case,u,f,a) for u,f in zip(d,s)])
print('precision max discrepancy',np.max(abs(recs[:,:,4:13]-P.reshape(7,-1,9))))
assert np.allclose(recs[:,:,4:13],P.reshape(7,-1,9),atol=1e-12,rtol=0.)
mass=recs[:,:,3]/np.sqrt(np.linalg.det(P))
err=np.max(abs(mass-a*case['width'].prod(1)))
print('equilibrium mass discrepancy excluding common Gaussian factor',err)
assert err<1e-11
# Evaluate the actual nested objective with a fixed-support perturbation.
# No truth values are used in the objective.
src=inspect.getsource(motion.fit)
src=src[:src.index('    bounds =')]+'    return objective,reduce,x\n'
env=vars(motion).copy()
exec(src,env)
objective,reduce,x=env["fit"](case,lib)
x=rng.normal(0,.6,len(x))
for reduced in (False,True):
 if reduced: x=reduce(x)
 h=3e-7
 loss,g=objective(x,.04,2.)
 errors=[]
 for i in range(10):
    v=rng.standard_normal(x.shape)
    v/=np.linalg.norm(v)
    fd=(objective(x+h*v,.04,2.)[0]-objective(x-h*v,.04,2.)[0])/(2*h)
    errors.append(abs(fd-v@g))
 print('reduced',reduced,'loss',loss,'max abs directional error',max(errors))
 assert max(errors)<1e-6
