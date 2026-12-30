import numpy as np
import native
from motion import fit

lib = native.compile_grid()
p = np.array([[3., 4., 4.]])
delta = np.array([3.,2.,2.])
shape = (3,5,5)
r = np.array([[*p[0], .6, *np.eye(3).ravel(), 3.75,3.75,3.75]])
image = native.render(lib,shape,delta,r)
assert native.backward(lib,delta,r,image).shape == (1,13)
case = dict(time=np.array([0., .5]), spacing=delta, center=p, nodes=p,
            t1=np.ones(1), tag=np.zeros((1,5)), sensitivity=np.ones(3),
            profile=np.stack([np.eye(3)]*2),
            weights=np.ones((1,1)), spatial=np.zeros((1,1,3)),
            radius=np.array([7.]), basis=np.eye(3)[None], width=np.ones((1,3)),
            peak=np.array([.6]), noise=np.array(.01),
            mix=np.tile(np.eye(2), (3,1,1)), cine=np.stack([image,image]),
            valid=np.ones((2,*shape),bool))
d,s,a=fit(case,lib)
for y,dims in zip((d,s,a),[(2,1,3),(2,1,3),(1,)]):
    assert y.shape == dims and np.isfinite(y).all()
print("Build and interface OK")
