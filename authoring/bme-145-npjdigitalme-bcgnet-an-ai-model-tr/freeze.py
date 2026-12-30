from model import Monitor
import torch,numpy as np
m=Monitor()
with np.load('/private/calibration.npz') as data:
    m.load_state_dict({k:torch.from_numpy(v) for k,v in data.items()})
with open('calibration.bin','wb') as f:
    for v in [*m.parameters(),*m.buffers()]:
        v.detach().numpy().astype('<f4').tofile(f)
