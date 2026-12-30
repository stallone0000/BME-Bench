import io
import sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
from network.model import DenseHead

def get():
    n = int.from_bytes(sys.stdin.buffer.read(8), "little")
    return torch.from_numpy(np.load(io.BytesIO(sys.stdin.buffer.read(n)), allow_pickle=False))

torch.manual_seed(29)
torch.use_deterministic_algorithms(True)
with torch.no_grad():
    head = DenseHead().eval()
    head.load_state_dict(dict(weight=get(), bias=get()), strict=True)
    for _ in range(int(sys.argv[1])):
        z, ids, lost, ref = get(), get(), get(), get()
        out = head(z, ids, lost, ref)
        if not (isinstance(out, torch.Tensor) and out.device.type == 'cpu' and
                out.dtype in (torch.float32, torch.float64) and
                tuple(out.shape) == (len(z), 12, 200)):
            raise ValueError("invalid output schema")
        sys.stdout.buffer.write(out.double().contiguous().numpy().tobytes())
        sys.stdout.buffer.flush()
