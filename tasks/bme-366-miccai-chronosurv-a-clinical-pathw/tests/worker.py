"""Run site extensions in a process separate from reference data and scoring."""
import io
import sys
from pathlib import Path
import numpy as np
import torch

wire = sys.stdout.buffer
log = sys.stdout
sys.stdout = sys.stderr
sys.path.insert(0, '/workspace')
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
src = Path('/workspace/pathway.py')
namespace = {'__name__': 'pathway', '__file__': str(src)}
exec(compile(src.read_bytes(), str(src), 'exec'), namespace)


def receive(n):
    stream = sys.stdin.buffer
    return [np.load(io.BytesIO(stream.read(int.from_bytes(stream.read(8), "little"))),
                    allow_pickle=False) for _ in range(n)]


def send(x, shape):
    if not isinstance(x, np.ndarray) or x.shape != shape or x.dtype not in (np.float32, np.float64):
        raise ValueError('Output schema')
    wire.write(x.astype(np.float64, copy=False).tobytes())
    wire.flush()


for _ in range(int(sys.argv[1])):
    model = namespace['Pathway']()
    batch = receive(6)
    send(model.harmonize(*batch), batch[3].shape)
    send(model.calibrate(*receive(3)), (10, 2))
