import io
import sys
import struct
import numpy as np
import torch

sys.path.insert(0, '/workspace')
from eeg.views import instrument
from eeg.config import EEGModelConfig
from eeg.spatial import PairwiseLegendreBias

torch.set_num_threads(2)
net = instrument()
out, sys.stdout = sys.stdout.buffer, sys.stderr
while size := sys.stdin.buffer.read(4):
    with np.load(io.BytesIO(sys.stdin.buffer.read(struct.unpack('<I', size)[0]))) as data:
        r = dict(data)
    kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    kernel.coeff.copy_(torch.tensor(r['coeff']))
    G = kernel.lead_field(r['xyz'], r['poles'])
    assert isinstance(G, np.ndarray) and G.dtype == np.float64
    assert G.shape == (len(r['xyz']), len(r['poles']))
    out.write(G.astype('<f8').tobytes())
    x, clock, fault = net.recover(r, G)
    assert isinstance(x, np.ndarray) and x.dtype in (np.float32, np.float64)
    assert x.ndim == 3 and 1 <= len(x) <= 32
    assert x.shape[1:] == (len(G), r['y'].shape[0]*r['y'].shape[2])
    out.write(struct.pack('<I', len(x)))
    out.write(x.astype('<f8').tobytes())
    for arr, cols in [(clock, int(r["gap"][0])+1), (fault, len(G)+1)]:
        assert isinstance(arr, np.ndarray) and arr.dtype in (np.float32, np.float64)
        assert arr.shape == (len(r["y"]), cols)
        out.write(arr.astype("<f8").tobytes())
    out.flush()
