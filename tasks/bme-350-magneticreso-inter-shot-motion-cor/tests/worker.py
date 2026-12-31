import io
import os,sys
import numpy as np
sys.path.insert(0,os.getcwd())
import pipeline
from mrtk.math.rigid_transform import build_trilinear_interpolation_matrix
from scipy.sparse import issparse

out = sys.stdout.buffer
holder = sys.stdout
sys.stdout = sys.stderr
def read():
    size = int.from_bytes(sys.stdin.buffer.read(8),"little")
    return np.load(io.BytesIO(sys.stdin.buffer.read(size)),allow_pickle=False)

def send(x):
    out.write(np.ascontiguousarray(x).tobytes())
    out.flush()

for _ in range(3):
    field,T = read(),read()
    M = build_trilinear_interpolation_matrix(field.shape,T)
    assert issparse(M) and M.shape == (field.size,)*2
    send(np.asarray(M @ field.ravel(),dtype=np.complex128))

while sys.stdin.buffer.peek(1):
    args = [read() for i in range(5)]
    for x in pipeline.process(*args):
        send(x)
