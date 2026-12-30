"""Headless reader for sequential phantom exports."""
import sys
from pathlib import Path
import numpy as np
import torch
from bench import sensor,Frame
from decoder import Tracker


def process(model, packets):
    for f,pilot,mask,readout,basis,y,s,r in packets:
        x = pilot.clone().requires_grad_(True)
        out = model(x/100., mask)
        grad = torch.stack([torch.autograd.grad(out[0],x,line,retain_graph=True)[0][0]
                            for line in readout]).double()
        a = (grad.flatten(1) @ basis.flatten(1).double().T).numpy()
        if f.index==0:
            track = Tracker(a,y,(len(basis)-len(f.tail))//3,s,r)
        yield track.append(a,y,grad,basis,f,r)


def stream(files):
    for path in files:
        with np.load(path) as p:
            t = lambda k: torch.from_numpy(p[k])
            f = Frame(int(p['index']),t('stimulus'),float(p['decay']),t('tail'),t('modes'),t('covariance'))
            yield f,t('pilot'),t('mask'),t('readout'),t('basis'),p['data'],int(p['active']),int(p['faults'])


if __name__=='__main__':
    torch.set_num_threads(1)
    for i,(x,u) in enumerate(process(sensor(int(sys.argv[1])),stream(sys.argv[3:]))):
        np.savez(Path(sys.argv[2])/f'frame-{i}.npz',neural=x,nuisance=u)
