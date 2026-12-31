"""Reproduce the model assets from the linked repository on a CPU torch host.

Run with the repository root as cwd. Supply an output directory as argv[1].
"""
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch

output=Path(sys.argv[1])
f=np.load('rl_train/reference_data/segmented.npz')
np.savetxt(output/'hips.txt',np.stack([f['q_hip_flexion_'+s] for s in 'rl'],axis=1))
with zipfile.ZipFile('checkpoints/stage4_coadaptation/model.zip') as z:
    state=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
prefix='policy_network.exo_policy_net.'
weights=np.concatenate([state[prefix+str(i)+'.'+key].numpy().ravel()
                        for i in (0,2,4) for key in ('weight','bias')])
assert len(weights)==10818
np.save(output/'net.npy',weights)
