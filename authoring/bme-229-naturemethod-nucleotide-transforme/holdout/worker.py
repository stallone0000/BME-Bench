import sys
import torch

sys.path.insert(0, '/workspace')
sys.path.append('/tests')
from layers import MultiHeadAttention
from fixtures import generate

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
seed = int(sys.argv[1])
with open(sys.argv[2], 'wb') as f:
    for r in range(12):
        for j in range(5):
            p = generate(seed, r, j)
            ans = MultiHeadAttention.plan(p)
            assert type(ans) is tuple and len(ans) == 2
            for x, dtype, shape in zip(ans, (torch.int64, torch.float64), ((30,), (2,3,30))):
                assert type(x) is torch.Tensor and x.dtype == dtype and x.shape == shape
                assert x.device.type == 'cpu' and x.layout == torch.strided
                f.write(x.detach().resolve_neg().contiguous().numpy().tobytes())
        print("compiled group", r+1, flush=True)
