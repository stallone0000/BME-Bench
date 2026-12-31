import sys
import numpy as np
import torch
from engine import reconstruct

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as data:
        x = reconstruct(**{k: torch.from_numpy(data[k]) for k in data.files})
    np.save(path + ".out", x.detach().numpy(), allow_pickle=False)
