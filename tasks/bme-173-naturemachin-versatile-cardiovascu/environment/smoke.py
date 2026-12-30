"""One shape check only. No quality assessment."""
import numpy as np
import torch

from engine import Engine


def example():
    n = np.arange(64)
    x = np.stack([np.exp(-((n-k)/6.)**2) for k in (18,22)])
    return dict(target=2, channels=np.array([0]), atlas=x[:,None],
                gap=np.zeros(64,bool), probe=np.zeros((1,64),'f'),
                init=np.ones(2)/2, cardio=np.full((4,2,2),.5),
                entry=np.ones(2)/2, change=np.tile([[0.,1.],[1.,0.]],(4,1,1)),
                hazard=np.ones((4,2,1)), prior=np.ones(1),
                gain=np.ones((1,2,1)), delay=np.zeros((1,2,1),int),
                index=np.tile(np.arange(0,64,4),(4,1,1)),
                tap=np.full((4,2),.25), burstprob=np.full((4,2),.1),
                cov=np.tile(np.eye(16),(4,2,1,1)),
                switch=np.ones((4,2,1,1)), style=np.ones(1), capacity=5,
                gates=np.zeros((4,4,64)), sensitivity=np.ones((4,2)),
                link=np.full((4,2,2,3),1./3), alarm=2,
                dump=np.ones((4,2),int), service=np.ones((4,1,2,2),int),
                retry=np.zeros((4,3)), pickup=np.zeros((4,3,16)))


if __name__ == '__main__':
    torch.manual_seed(123)
    with torch.inference_mode():
        model = Engine().eval()
        paths = model.start(example())
        mass, risk = model.step(np.zeros((1,16)), np.zeros((1,4),int))
    for arr, shape in [(mass,(1,2,1,5)), (risk,(1,6)), (paths,(2,1,7,64))]:
        assert type(arr) is np.ndarray and arr.shape == shape
        assert arr.dtype in (np.float32,np.float64) and np.isfinite(arr).all()
    print('Interface OK')
