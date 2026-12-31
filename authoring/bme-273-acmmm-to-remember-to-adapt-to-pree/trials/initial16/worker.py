import sys
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits
threadpool_limits(1)
sys.path.insert(0, '/workspace')
from trainer import observations, propose

memory = {}
while True:
    data = sys.stdin.buffer.read(9061*8)
    if not data:
        break
    x = np.frombuffer(data, dtype='<f8')
    if x[0]:
        memory = {}
    evidence = observations(x[1:9001].copy().reshape(300,10,3), memory)
    student, teacher = x[9001:].copy().reshape(2,10,3)
    raw = np.asarray(propose(evidence, student, teacher, memory))
    if np.iscomplexobj(raw):
        raise ValueError("Expected real weights")
    w = np.asarray(raw, dtype='<f8')
    if w.shape != (10,3):
        raise ValueError("Expected (10,3)")
    sys.stdout.buffer.write(w.tobytes())
    sys.stdout.buffer.flush()
