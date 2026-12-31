"""One schema check. Run with --hooks after implementing both methods."""
import sys
import numpy as np
import torch
from models import Volume, check
from general import CineInterpolator

torch.manual_seed(0)
torch.set_num_threads(2)
model = Volume().eval()
module = CineInterpolator()
print('loaded',type(model).__name__,type(module).__name__)
if '--hooks' in sys.argv:
    k = np.zeros((2,5,8,64,64),np.complex64)
    k[...,0,0] = 8
    shot = np.tile(np.arange(64)%4,(2,5,1))
    with torch.no_grad():
        x = model.recover(k,shot,.02)
        check(x,(5,8,64,64))
        sa = x.transpose(0,1)[:,None]
        pair,z = module(sa[:,:,:-1],sa[:,:,1:],0)
        check(pair,(32,2,64,64))
        check(z,(32,3,32,32),-10,10)
    print('interface OK')
