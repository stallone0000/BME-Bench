"""One quiet artificial record, checking signatures and storage only."""
import numpy as np
import torch
from engine import schedule, reverse
from model import PCAEmbedder


def smoke():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    p,c,k,d = 3,8,20,12
    atoms = rng.normal(size=(c,k,d))
    atoms -= atoms.mean(axis=0)
    B = np.linalg.qr(atoms.reshape(c*k,d))[0].reshape(c,k,d)
    spec = dict(B=B, basis=np.linalg.qr(rng.normal(size=(200,k)))[0].T,
                drift=np.zeros((4,4,4,16,16)), relay=np.full((4,4,2),.5),
                flip=np.zeros((4,4,4)),
                monitor=np.zeros((4,4,5,2,16)), threshold=np.zeros((4,4,2)),
                jitter=np.tile(np.eye(2),(4,4,1,1)),
                backup=np.tile(np.eye(c),(4,3,1,1)), settle=np.ones((2,4,5,3)),
                start=np.full((4,4),1/16), prior=np.tile(np.eye(d),(4,1,1)),
                duration=np.full((2,4,4,5),.2),
                jump=np.tile((1-np.eye(4))[:,None,:]/3,(2,1,4,1)),
                gain=np.ones(3), delay=np.zeros((4,3),dtype=int),
                mix=np.tile(np.eye(c),(4,3,1,1)),
                artifact=np.zeros((3,c,200,4)), color=np.tile(np.eye(4),(4,1,1)),
                rho=np.zeros((3,c)), sigma=np.ones((3,c)),
                masks=np.ones((4,3,c,200),bool), pattern=np.zeros(p,dtype=int))
    spec["masks"][3] = False
    process = schedule()
    code = PCAEmbedder(200,512,20).encode_views(spec, np.zeros((p,3,c,200)))
    x = rng.normal(size=(p,c,k))
    eps,(S,L,H) = process.condition(spec,code,x,100)
    for a,shape in [(code,(p,512)),(eps,x.shape),(S,(p,d,d)),
                    (L,(p-1,d,d)),(H,(p,5,5))]:
        assert a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all()
    assert reverse(process,x,100,eps).shape == x.shape
    print('Interface OK')


if __name__ == '__main__':
    smoke()
