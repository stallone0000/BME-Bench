"""Run the two submitted operators in a clean interpreter."""
import sys
import os
import random
import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)
out = sys.stdout.buffer
sys.stdout = sys.stderr
from src.pipeline import calibrate

def checked(array, shape, lo, hi):
    if not (isinstance(array,np.ndarray) and array.dtype == np.float32 and array.shape==shape
            and np.isfinite(array).all() and array.min()>=lo and array.max()<=hi):
        raise ValueError("invalid return")
    return np.ascontiguousarray(array).tobytes()

shape = (10,80,96)
size = 4*int(np.prod(shape))
while True:
    buf = sys.stdin.buffer.read(15*size)
    if not buf:
        break
    pack = np.frombuffer(buf,dtype=np.float32).copy()
    images,teacher,flipped = pack[:3*size//4].reshape(3,*shape)
    features = pack[3*size//4:].reshape(10,12,80,96)
    f,p = calibrate(images,teacher,flipped,features)
    out.write(checked(f,(9,2,80,96),-24,24))
    out.write(checked(p,shape,0,1))
    out.flush()
