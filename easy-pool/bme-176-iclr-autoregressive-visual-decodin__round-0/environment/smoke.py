import numpy as np
import torch
from calibration import instrument
from inverse import infer

def example():
    rng=np.random.default_rng(73)
    return dict(eeg=rng.normal(size=(6,2,12,390)).astype('f'),live=np.ones((6,12),bool),
                h=rng.normal(size=(8,12,200)),gain=np.ones((6,12)),
                nuisance=np.zeros((6,29,12,390)),cov=np.eye(12),rho=.1,
                initial=np.ones(6)/6,transition=np.ones((5,6,6))/6,isi=30,scatter=.1)

if __name__=='__main__':
    net=instrument()
    pr,m=infer(example())
    assert pr.shape==(2,6,6) and m.shape==(2,6,8)
    assert np.allclose(pr.sum(-1),1)
    y=net.render(torch.tensor(m[:,0],dtype=torch.float32))
    assert y.shape==(2,4,8,8) and torch.isfinite(y).all()
    print('Interface OK')
