"""Interface check only. No accuracy or dynamics checks."""
import numpy as np
from column import identify
from network import replay

def check():
    b,n,r,m,l = 1,4,1,3,4
    data = dict(dose=np.array([[.3]]),mean=np.array([[5.,5.,20.,.4]]),
                spread=np.array([[.3,.5,8.,.12]]),
                recovery=np.full((b,n),500.),use=np.full((b,n),.5),leak=np.full((b,n,r,m),.25),
                basis=np.eye(n)[None], nugget=np.array(.2),
                initial=np.ones((b,n,r,3)),drive=np.zeros((b,n,r,2*m)),
                sensor=np.tile(np.eye(2),(b,n,r,1,1)),
                color=np.tile(np.eye(2)*.03,(b,n,r,1,1)),
                drift=np.ones(b),obs=np.ones((b,n,r,m,2)),
                weight=np.zeros((b,n,n)),lag=np.ones((b,n,n),int),
                start=np.ones((b,n,3)),probe=np.zeros((b,n,l)),sham=np.zeros((b,n,l)))
    data['probe'][0,0,0] = .1
    for v in data.values():
        v.flags.writeable = False
    p = identify(data)
    assert p.shape == (b,n,4) and p.dtype == np.float64 and np.isfinite(p).all()
    p.flags.writeable = False
    x = replay(data,p)
    assert x.shape == (b,n,2,l,3) and x.dtype == np.float64 and np.isfinite(x).all()
    print('interface OK')

if __name__ == '__main__':
    check()
