import numpy as np
import torch
from calibration import instrument
from inverse import infer

if __name__ == '__main__':
    p = dict(eeg=np.zeros((6,1,12,390),'f'), live=np.ones((6,12),bool),
             h=np.zeros((8,12,200)), gain=np.ones((6,12)),
             nuisance=np.zeros((6,29,12,390)), cov=np.eye(12), rho=0.,
             initial=np.ones(6)/6, transition=np.ones((5,6,6))/6,
             isi=30, scatter=.3, pair_transition=np.ones((5,30,30))/30,
             polarity=np.ones((6,6)), attention=np.zeros((12,200)),
             decay=.5, depth=.3, seen=6, flip=np.full((5,30,30),.5),
             diode=np.zeros((6,1)), sigma=1., mixing=np.zeros((6,4)),
             pickup=np.zeros((6,4,12,390)))
    pr,m = infer(p)
    assert pr.shape == (1,6,6) and m.shape == (1,6,8)
    y = instrument().render(torch.tensor(m[:,0],dtype=torch.float32))
    assert y.shape == (1,4,8,8) and torch.isfinite(y).all()
    print('Interface OK')
