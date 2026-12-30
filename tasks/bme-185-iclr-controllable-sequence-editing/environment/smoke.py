"""A shape check with placeholder readings."""
import numpy as np
from model import load_model

def main():
    n,t,m,k=2,2,10,4
    b=dict(history=np.ones((n,6,8)),
           calendar=np.tile([[2025,1,1,i] for i in range(6+t)],(n,1,1)),
           condition=np.zeros((n,t,4)),keep=np.zeros((n,t,3)),
           mix=np.tile(np.eye(2).repeat(5,0),(n,1,1)),channel=np.tile([0,1,2,0,3],(n,2)),
           factor=np.tile(.05*np.eye(6),(n,1,1)),bias=np.tile(.01*np.eye(m,k),(n,1,1)),
           slope=np.zeros((n,m,k)),retain=np.full((n,m),.1),
           uptake=np.full((n,m),.2),elute=np.full((n,m),.2),
           exchange=np.full((n,m),.1),sigma=np.full((n,m),.01),
           log_reading=np.zeros((n,m)))
    model=load_model()
    u,s=model.reconstruct(b)
    y=model.simulate(b,u)
    for a,shape in [(u,(n,t,3)),(s,(n,k)),(y,(n,t,8))]:
        assert type(a) is np.ndarray and a.dtype==np.float64
        assert a.shape==shape and np.isfinite(a).all()
    print('interface OK')

if __name__=='__main__':
    main()
