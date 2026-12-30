import sys,random,os
import numpy as np
import cv2,torch
sys.path.insert(0, os.getcwd())
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
from src.pipeline import calibrate

def receive(shape):
    size = 4*int(np.prod(shape))
    buf = sys.stdin.buffer.read(size)
    if len(buf)!=size:
        raise EOFError
    return np.frombuffer(buf,'f').reshape(shape).copy()

shape = (10,80,96)
for _ in range(128):
    flow,soft = calibrate(receive(shape),receive(shape),receive(shape),receive((10,12,80,96)))
    for arr,dims in ((flow,(9,2,80,96)),(soft,shape)):
        if not isinstance(arr,np.ndarray) or arr.shape!=dims or arr.dtype!=np.float32:
            raise ValueError('invalid array')
        sys.stdout.buffer.write(np.asarray(arr).tobytes())
    sys.stdout.buffer.flush()
