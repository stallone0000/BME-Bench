import io
import sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
from network.model import DenseHead

def get():
    n = int.from_bytes(sys.stdin.buffer.read(8), "little")
    return torch.from_numpy(np.load(io.BytesIO(sys.stdin.buffer.read(n)), allow_pickle=False))

torch.set_num_threads(1)
torch.manual_seed(29)
torch.use_deterministic_algorithms(True)
with torch.no_grad():
    state = dict(weight=get(), bias=get())
    for _ in range(int(sys.argv[1])):
        head = DenseHead().eval()
        head.load_state_dict(state, strict=True)
        ids, ref, config = get(), get(), get()
        if config[1]:
            head.weight.zero_()
            head.bias.zero_()
        for k in range(config[0]):
            def read(dtype, shape):
                x = np.empty(shape,dtype)
                if sys.stdin.buffer.readinto(x)!=x.nbytes:
                    raise EOFError
                return torch.from_numpy(x)
            args = (read('f4',(1,3,8,48)),ids,read('?',(1,3,8)),ref)
            snapshot = [arg.clone() for arg in args]
            out = head(*args)
            if any(not torch.equal(a,b) for a,b in zip(args,snapshot)):
                raise ValueError('input changed')
            if not (isinstance(out, torch.Tensor) and out.device.type == 'cpu' and
                    out.dtype in (torch.float32, torch.float64) and tuple(out.shape) == (1,12,200)):
                raise ValueError('output schema')
            sys.stdout.buffer.write(out.double().contiguous().numpy().tobytes())
            sys.stdout.buffer.flush()
