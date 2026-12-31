import sys
import numpy as np
import torch

torch.set_num_threads(1)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
sys.path.insert(0, '/workspace')
from models.session import Session


class Reader:
    def read(self, n):
        return sys.stdin.buffer.read(n)


def receive(count):
    return [torch.from_numpy(np.lib.format.read_array(Reader(), allow_pickle=False))
            for _ in range(count)]


def send(x, expected):
    if x.shape != expected or x.dtype != torch.float64:
        raise ValueError('invalid submission tensor')
    sys.stdout.buffer.write(x.detach().numpy().tobytes())
    sys.stdout.buffer.flush()


b = int(sys.argv[1])
session = Session(*receive(3))
send(session.predict(*receive(3)), (b, 12, 48, 6))
for _ in range(4):
    send(session.control(*receive(4)), (b, 30, 9))
