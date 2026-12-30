import numpy as np
import torch
from evaluation_hook import Decoder, _track_volume_single_direction

torch.manual_seed(0)
frames = [(z,np.zeros((64,64),np.float32),np.array([[31,32,9,10,.6]],np.float32)) for z in range(2)]
out = _track_volume_single_direction(Decoder().eval(),frames,(.8,.8,2.),.8)
assert out.shape[1:] == (6,) and np.isfinite(out).all()
print("Interface OK", out.shape)
