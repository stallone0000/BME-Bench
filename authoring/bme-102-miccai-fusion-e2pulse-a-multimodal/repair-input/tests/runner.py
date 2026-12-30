import sys
import io
import numpy as np
sys.path.insert(0,'/workspace')
from train_utils.data_loader import FusionDataset
from train_utils.model_handler import FusionGenerator

def read(n):
    data = sys.stdin.buffer.read(n)
    if len(data)!=n:
        raise EOFError
    return data

for _ in range(61):
    with np.load(io.BytesIO(read(int.from_bytes(read(4),'little'))),allow_pickle=False) as z:
        record = dict(z)
    event,rgb,offset = FusionGenerator.condition(FusionDataset.demix(record))
    for raw,n in zip((event,rgb,offset),(960,960,5)):
        a = np.asarray(raw)
        if a.shape!=(n,) or np.iscomplexobj(a):
            raise ValueError('Expected a real vector')
        sys.stdout.buffer.write(a.astype('<f8').tobytes())
    sys.stdout.buffer.flush()
