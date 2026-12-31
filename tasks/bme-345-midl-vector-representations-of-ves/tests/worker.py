"""Numerical workspace process. One scan at a time, no reference labels."""
import sys
import json
import numpy as np

sys.path.insert(0,sys.argv[1])
from pipeline import reconstruct
import os
channel = os.fdopen(int(sys.argv[2]), 'wb')
for line in sys.stdin.buffer:
    scan = {}
    for key,(shape,dtype) in json.loads(line).items():
        data = sys.stdin.buffer.read(int(np.prod(shape))*np.dtype(dtype).itemsize)
        scan[key] = np.frombuffer(data,dtype).reshape(shape).copy()
    for x in reconstruct(scan):
        channel.write(np.asarray(x,dtype='<f8').tobytes())
    channel.flush()
