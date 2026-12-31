import sys
import numpy as np
import torch
torch.manual_seed(0)
np.random.seed(0)
sys.path.insert(0, '/workspace')
from normalization import FoldStandardizer
from losses import HierarchyConsistencyLoss

torch.set_num_threads(2)
def send(arr,shape):
    if not isinstance(arr,np.ndarray) or arr.dtype.kind!='f' or arr.shape!=shape:
        raise ValueError("output shape or type")
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite output")
    sys.stdout.buffer.write(arr.astype('<f8').tobytes())
    sys.stdout.buffer.flush()

def read(shape):
    return np.frombuffer(sys.stdin.buffer.read(8*np.prod(shape)),dtype='<f8').reshape(shape).copy()

for _ in range(int(sys.argv[1])):
    stride = read((100,36))
    walk = read((600,36))
    send(FoldStandardizer().restore(stride,walk),walk.shape)
    heads = {k: read((5,n)) for k,n in zip(
        'binary coarse fine regression vga_class vga_regression gender age tug neuro_fine'.split(),
        [2,3,8,1,5,1,2,1,1,4])}
    b,c,f = HierarchyConsistencyLoss().reconcile(heads)
    for x,n in zip((b,c,f),(2,3,8)):
        send(x,(5,n))
