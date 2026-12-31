"""One tiny interface check only."""
import numpy as np
from td_mechHyp import MisfitTD, predict


def smoke():
    f = np.zeros((1,5,98))
    f[:,:3,:] = np.array([-.1,-.5,-1.7])[None,:,None]
    s = dict(initial=np.full((1,64),.2),times=np.arange(6.),mean=f,
             modes=np.zeros((1,5,98,16)),data=np.zeros((1,4,64,3)),
             design=np.zeros((1,4,64,3,22)),sigma=np.full((1,4,1,3),.01),
             period=np.ones((1,4,64,2)))
    for finite in (False,True):
        out = predict(s['initial'],s['times'],f,finite)
        assert out.shape == (1,5,64,3) and np.isfinite(out).all()
    z = MisfitTD(s).calibrate()
    assert z.shape == (1,33) and np.isfinite(z).all()
    print("Interface OK")


if __name__ == '__main__':
    smoke()
