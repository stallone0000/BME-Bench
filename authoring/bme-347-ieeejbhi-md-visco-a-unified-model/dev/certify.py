import sys
import io
from types import SimpleNamespace
import numpy as np
sys.path[:0] = ['/tests','/workspace']
from verify import predict,episode
from converter import convert

x,_ = episode(6231,1,4)
out=[a.numpy().copy() for a in convert(x)]
def simulate(arrays):
    stream = io.BytesIO(b''.join(z.tobytes() for z in arrays))
    return predict(SimpleNamespace(stdin=io.BytesIO(),stdout=stream),x)
simulate(out)
print('clean inference reconstructed')
for k,label in enumerate(['weight sum','pressure','electrical consistency','arterial consistency','nonfinite']):
    modified=[z.copy() for z in out]
    modified[k%4][0,0] += np.nan if k==4 else (300 if k==1 else .01)
    try:
        simulate(modified)
    except ValueError as e:
        print('rejected',label,str(e))
    else:
        raise AssertionError(label)
