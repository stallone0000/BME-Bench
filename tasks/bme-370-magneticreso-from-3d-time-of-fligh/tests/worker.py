import sys
import numpy as np
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
np.random.seed(0)
sys.path.insert(0, "/workspace")
from physics import reconstruct

for line in sys.stdin:
    directory = line.strip()
    with np.load(directory + "/input.npz", allow_pickle=False) as bundle:
        scan = {key: torch.as_tensor(bundle[key]) for key in bundle}
    out = reconstruct(scan)
    np.save(directory + "/out.npy", out.numpy(), allow_pickle=False)
    print("done", flush=True)
