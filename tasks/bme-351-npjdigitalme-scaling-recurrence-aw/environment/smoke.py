"""Tiny interface test only. No label or quality checks."""
import numpy as np
from model import load_decoder, forecast
from run import repair

def smoke():
    ref = np.tile(np.eye(5)[:,:4], (1, 10, 1))[:,:48]
    p = dict(day=np.array([[30,61],[33,60]]), tier=np.array([1,2]),
             annual=np.full((2,3),.3), lab=np.zeros((2,2,4)),
             lot=np.zeros((2,2),int), qc=ref.copy(), reference=ref,
             claim=np.zeros((2,2,3),int), sigma=np.full(4,.3),
             signature=np.zeros((4,4)), burden=np.full((2,3),.1),
             persist=np.array(.5), copy=np.array(.2),
             sens=np.full(3,.8), fp=np.full(3,.05))
    net = load_decoder()
    first, mass = repair(net, p)
    assert first.shape == (2,6,3) and first.dtype.kind in 'iu'
    assert mass.shape == (2,6) and mass.dtype.kind == 'f'
    assert np.all((first>=1)&(first<=3))
    assert np.all((mass>=0)&(mass<=1))
    assert np.all(abs(mass.astype(float).sum(1)-1)<=1e-7)
    assert forecast(net,p,first).shape == (2,6,2,3)
    print("Interface OK")

if __name__ == '__main__':
    smoke()
