import sys
sys.path.insert(0,'/workspace')
import numpy as np
import torch
from utils_builder import Projector, Alignment
if not issubclass(Projector, Alignment):
    raise TypeError("Projector must extend Alignment")
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
torch.use_deterministic_algorithms(True)
for _ in range(int(sys.argv[1])):
    beats = np.frombuffer(sys.stdin.buffer.read(64*7*8*200*4),'<f4').reshape(64,7,8,200).copy()
    reports = np.frombuffer(sys.stdin.buffer.read(64*6*4),'<f4').reshape(64,6).copy()
    with torch.no_grad():
        result = Projector()(beats, reports)
    if not isinstance(result, tuple) or len(result)!=2:
        raise ValueError('return (x,y)')
    for v in result:
        if not isinstance(v,np.ndarray) or v.shape!=reports.shape or v.dtype.kind!='f':
            raise ValueError('expected floating projection matrices')
        sys.stdout.buffer.write(v.astype('<f4').tobytes())
    sys.stdout.buffer.flush()
