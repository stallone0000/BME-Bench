"""Single interface check. No accuracy target."""
import numpy as np
import bank

if __name__ == '__main__':
    rng = np.random.default_rng(42)
    draw = rng.standard_normal
    n = 32
    p = dict(eeg=.1*draw((28,n)), valid=np.ones((28,n),bool),
             G=draw((28,4)), H=draw((28,4)), B=draw((28,3)),
             sigma=np.ones(28)*.1, h=np.eye(4,13,3),
             vowels=rng.random((6,4)),noise=draw((n//8,32)))
    net = bank.load()
    w,d = net.model.separate(p)
    x = net.align(p,w,d)
    for v,shape,lo,hi in [(w,(4,n),-4,4),(d,(n,),-1,1),(x,(4,n),0,1.3)]:
        assert isinstance(v,np.ndarray) and v.shape==shape and v.dtype==np.float64
        assert np.all((v>=lo)&(v<=hi))
    y = bank.render(net,x,p["noise"])
    assert y.shape==(4,n) and np.isfinite(y).all()
    print("interface OK")
