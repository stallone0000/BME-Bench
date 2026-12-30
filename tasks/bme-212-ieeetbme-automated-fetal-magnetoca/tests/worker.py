import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from reconstruct import reconstruct

torch.set_num_threads(2)
def read(shape,dtype=np.float64):
    data = sys.stdin.buffer.read(int(np.prod(shape))*np.dtype(dtype).itemsize)
    return np.frombuffer(data,dtype).reshape(shape).copy()


if __name__ == '__main__':
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    while sys.stdin.buffer.read(1):
        sensors = read((16,3))
        mask = read((16,3),np.bool_)
        c = int(mask.sum())
        noise = read((2000,c))
        field = read((12,250,c))
        r,m = reconstruct(sensors,mask,noise,field)
        output.write(r.tobytes())
        output.write(m.tobytes())
        output.flush()
