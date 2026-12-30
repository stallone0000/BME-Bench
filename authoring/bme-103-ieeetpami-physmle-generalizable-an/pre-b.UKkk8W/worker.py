"""The measurement process sees only sensor packets. No pickle exchanges."""
import sys
import numpy as np

sys.path.insert(0, '/workspace')
import camera

for message in sys.stdin:
    packet, result = message.rstrip().split()
    with np.load(packet,allow_pickle=False) as z:
        values = camera.run(*(z[k] for k in z.files))
    if len(values)!=5 or not all(isinstance(a,np.ndarray) and a.dtype==np.float64 for a in values):
        raise ValueError('five float64 arrays required')
    np.savez(result,*values)
    print('done',flush=True)
