import sys
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
np.random.seed(0)
sys.path.insert(0, '/workspace')
from networks import INR

folder = Path(sys.argv[1])
for path in sorted(folder.glob('in-*.npz')):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    data['sigma'] = float(data['sigma'])
    answer = INR.fit_scan(**data)
    if not isinstance(answer, tuple) or len(answer) != 2:
        raise TypeError('expected a tuple of arrays')
    for label, a, shape in zip(('p','t'), answer, (data['m0'].shape+(6,), data['navigator'].shape)):
        if not isinstance(a, np.ndarray) or a.dtype.kind != 'f' or a.shape != shape:
            raise TypeError('invalid array specification')
        np.ascontiguousarray(a, dtype=np.float64).tofile(folder/(label+path.stem))
