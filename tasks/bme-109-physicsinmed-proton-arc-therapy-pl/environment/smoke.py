"""One small interface example. No physics or performance grading."""
import json
import numpy as np
from trajectory import plan


def example():
    nominal = np.array([89.,94.,100.,105.])
    return dict(
        wet=np.tile(nominal,(3,8,16,1)),obstruction=np.zeros((8,16,4)),
        windows=[[(k,np.arange(110,82,-4))] for k in (0,9)],
        pitch=2.,spots=np.full(16,81),mu=np.full(16,78),period=4.,phase0=0.,
        machine=dict(v_max=5.,a_max=.5,a_min=-.5,j_max=.5),window=1.5,
        levels=16,up=5.5,down=.6,band=8,goal=3.,floor=1.,limits=[2.,2.,2.,50.])


if __name__=='__main__':
    case=example()
    out=plan(case)
    assert set(out)=={'choice','trim','speed'}
    for key,n in [('choice',2),('trim',14),('speed',14)]:
        assert type(out[key]) is list and len(out[key])==n
        assert all(type(z) is int for z in out[key])
    assert len(json.dumps(out,allow_nan=False).encode())<=32768
    print('Interface OK')
