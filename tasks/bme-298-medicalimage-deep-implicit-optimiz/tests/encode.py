"""Process boundary for the editable feature extractor."""
import sys
from pathlib import Path
import random
import numpy as np
import torch

sys.path.insert(0, '/workspace')
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
from models.lku2d import FeatureBank


def require(ok):
    if not ok:
        raise ValueError("Feature contract violation")


with torch.no_grad():
    folder = Path(sys.argv[1])
    for i in range(int(sys.argv[2])):
        with np.load(folder / f'{i}.npz', allow_pickle=False) as data:
            scan = dict(data)
        features = FeatureBank().eval()(scan)
        require(type(features) in (tuple, list) and len(features) == 2)
        for f, n in zip(features, (48,96)):
            require(isinstance(f, torch.Tensor) and f.device.type == 'cpu'
                    and f.dtype == torch.float32 and f.ndim == 4
                    and 2 <= f.shape[1] <= 8 and f.shape == (2,f.shape[1],n,n))
            f.detach().contiguous().numpy().tofile(folder / f'{i}-{n}.bin')
