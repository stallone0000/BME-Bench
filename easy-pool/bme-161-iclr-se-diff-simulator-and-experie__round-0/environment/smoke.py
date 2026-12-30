"""Import, shape and differentiation smoke only."""
import numpy as np
import torch
from engine import instrument, probe
from utils.calibration import fit
from utils.simulator_trainer import get_simulator_loss

if __name__ == '__main__':
    u = np.linspace(-.9,.9,10)
    phase = np.tile((np.arange(300)-100)*.015,(10,1))
    data = dict(u=u, phase=phase, y=np.zeros((10,12,300)), sigma=np.full((10,12),.02),
                rho=.97, center=np.array([-1.,-.23,0.,.24,1.6]),
                width=np.array([.18,.08,.1,.08,.30]))
    eta = fit(data)
    assert [x.shape for x in eta] == [(5,)]*3+[(8,5)]*2
    decoder, sched = instrument()
    xt, eps, t = probe(33)
    loss = get_simulator_loss(sched,decoder,xt,eps,t,eta,u[:4],phase[:4])
    assert loss.shape == (3,)
    assert torch.autograd.grad(loss.sum(),eps)[0].shape == eps.shape
    print('Interface OK')
