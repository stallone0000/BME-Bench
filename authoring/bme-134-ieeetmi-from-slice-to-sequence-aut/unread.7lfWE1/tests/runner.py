import sys
import numpy as np
import torch

sys.path.insert(0,'/workspace')
from evaluation_hook import Decoder, _track_volume_single_direction

torch.manual_seed(0)
torch.set_num_threads(1)
net = Decoder().eval()
for i in range(int(sys.argv[2])):
    stem = sys.argv[1] + '/' + str(i)
    with np.load(stem+'.npz',allow_pickle=False) as data:
        vol, det, meta = (data[k] for k in ('vol','det','meta'))
    frames = ((z,img,det[det[:,0]==z,1:]) for z,img in enumerate(vol))
    out = _track_volume_single_direction(net,frames,tuple(meta[:3]),float(meta[3]))
    np.save(stem+'.npy',out,allow_pickle=False)
