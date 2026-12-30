from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from graph import SensorGraph
from trajectory import Trajectory

torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(1)

def save(index,name,value,n,width):
    if (type(value) is not np.ndarray or value.shape != (n,width)
            or value.dtype != np.float64 or not np.isfinite(value).all()):
        raise ValueError(f"invalid output {name}")
    np.save(f'{index}-{name}.npy',value,allow_pickle=False)

for i in range(int(sys.argv[2])):
    with np.load(f'{i}.npz',allow_pickle=False) as f:
        args = [f[k] for k in f.files]
    n = len(args[0])
    if sys.argv[1]=='restore':
        result = SensorGraph.restore(*args)
        if type(result) is not tuple:
            raise TypeError('expected tuple')
        z,d = result
        save(i,'z',z,n,12)
        save(i,'d',d,n,2)
    else:
        tokens,xyz,lead,atlas = args
        out = Trajectory.decode(tokens,SensorGraph(xyz,lead),lead,atlas)
        save(i,'a',out,n,6)
