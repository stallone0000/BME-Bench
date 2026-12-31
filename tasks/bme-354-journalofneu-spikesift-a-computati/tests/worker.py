"""Isolated prediction process. Input contains digitizer data only."""
import sys
import numpy as np
sys.path.insert(0,'.')
from arraycore.pipeline import sort_epoch

def receive(shape):
    data = sys.stdin.buffer.read(2*np.prod(shape))
    return np.frombuffer(data,np.int16).reshape(shape).copy()

sites = np.column_stack((np.zeros(16),15*np.arange(16))).astype('f')
while sys.stdin.buffer.peek(1):
    raw = receive((20000,16))
    ref = receive((8,40,16))
    d, result = sort_epoch(raw,ref,sites.copy())
    sys.stdout.buffer.write(np.array([d,len(result)],float).tobytes()+result.tobytes())
    sys.stdout.buffer.flush()
