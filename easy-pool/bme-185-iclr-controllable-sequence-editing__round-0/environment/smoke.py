"""One small interface check. Readings are arbitrary placeholders."""
import numpy as np
from model import load_model

def main():
    n,t,m,k=1,2,4,2
    b=dict(history=np.ones((n,6,8)),
           calendar=np.array([[[2025,1,1,i] for i in range(6+t)]]),
           condition=np.zeros((n,t,4)),keep=np.zeros((n,t,3)),
           mix=np.array([[[1.,0.],[0.,1.],[1.,0.],[0.,1.]]]),
           channel=np.array([[0,1,2,3]]),factor=.05*np.eye(6)[None],
           bias=np.full((n,m,k),.01),sigma=np.full((n,m),.01),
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
