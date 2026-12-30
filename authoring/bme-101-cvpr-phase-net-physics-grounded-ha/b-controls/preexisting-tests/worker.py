"""One model per stream. The parent sends one frame at a time."""
import sys
import random
import types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from restrict import libraries_only
sys.path.pop(0)
import numpy as np
import torch

stage = sys.argv[1]
camera = stage == 'spatial'
source = '/workspace/' + stage + '.py'
module = types.ModuleType(stage)
module.__file__ = source
sys.modules[stage] = module
namespace = vars(module)
input_shape = (8,8,8) if camera else (4,)
output_shape = (8,8) if camera else (2,)
n = 8*int(np.prod(input_shape))
sink = sys.stdout.buffer
sys.stdout = sys.stderr
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)
with open(source,'rb') as f:
    code = compile(f.read(),source,'exec')
libraries_only()
exec(code,namespace)
model = namespace['SpatialAttentionHead' if camera else 'PulseTracker']
with torch.no_grad():
    while marker := sys.stdin.buffer.read(1):
        if marker == b'R':
            op = model(8 if camera else 4).eval()
            continue
        frame = np.frombuffer(sys.stdin.buffer.read(n),dtype='<f8').reshape(input_shape).copy()
        out = np.asarray(op(frame))
        if out.shape != output_shape or out.dtype.kind not in 'fiu':
            raise ValueError('unexpected output shape or type')
        sink.write(out.astype('<f8').tobytes())
        sink.flush()
