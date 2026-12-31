"""Calibration worker. No acquired or clean data cross this boundary."""
import sys
import numpy as np
from grogify import calibrate


def compute(scan):
    n,l,j,d = scan['offsets'].shape
    c = len(scan['reference'])
    field, bank = calibrate(scan)
    for a,shape,kind in [(field,(l,n,n),'f'),(bank,(n,l,c,j,c),'c')]:
        if not isinstance(a,np.ndarray) or a.shape!=shape or a.dtype.kind!=kind:
            raise ValueError(f'expected {kind} {shape}')
        if not np.isfinite(a).all():
            raise ValueError('nonfinite')
    return field.astype('<f8'), bank.astype('<c16')


if __name__=='__main__':
    for line in sys.stdin:
        path = line.strip()
        with np.load(path+'.npz',allow_pickle=False) as f:
            result = compute(dict(f))
        with open(path+'.bin','wb') as out:
            for arr in result:
                arr.tofile(out)
        print('done',flush=True)
