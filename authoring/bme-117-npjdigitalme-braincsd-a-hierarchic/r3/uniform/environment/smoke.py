"""Interface check on a miniature scan."""
import numpy as np
from acquisition import reconstruct, calibrate

rng = np.random.default_rng(27)
T, V = 30, 12
raw = (rng.normal(size=(T,V,3)), np.zeros((T,V)), np.ones(T),
       np.tile([.5,1.,1.5], (T,1)), np.ones(6))
net = np.arange(V) % 6
x = calibrate(raw, net)
scan = dict(network=net, basis=rng.normal(size=(T,10)), block=np.arange(10)//2,
            library=np.tile(np.eye(V),(2,1,1)), nuisance=rng.normal(size=(T,2)),
            sigma=np.full((T,V),.1), valid=np.ones((T,V),bool),
            shift=np.zeros(V), index=np.tile(np.arange(V)[None,:,None],(T,1,3)),
            mix=np.tile([1.,0.,0.],(T,V,1)))
scan.update(gate=np.full((5,6),.5),memory=np.zeros((10,6)),span=np.array(1.),
            packet=net%2,slope=np.zeros_like(x),sensitivity=np.ones(V),
            decay=np.full(2,.5),ar=np.array(.5),sd=np.array(.3))
scan.update(mate=np.arange(V)^1, link=np.zeros((5,V)), region=net%2,
            drain=np.roll(np.arange(V),1), response=np.ones(V), storage=np.array(.5),
            persist=np.array(.5), diversion=np.array(.2), swing=np.array(.1),
            saturation=np.ones(V))
y, c, d, r = reconstruct(x, scan)
for a, shape in [(y,(T,V)),(c,(6,V,V)),(d,(6,V,V)),(r,(6,V,V))]:
    assert isinstance(a,np.ndarray) and a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all()
print('Interface OK')
