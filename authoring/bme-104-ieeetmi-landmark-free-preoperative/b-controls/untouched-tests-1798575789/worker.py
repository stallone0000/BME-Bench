import sys,os,hashlib
import numpy as np
sys.path.insert(0,os.getcwd())
import engine

def digest(f):
    return [(k,a.shape,a.dtype,hashlib.sha256(a.tobytes()).digest()) for k,a in f.items()]

with os.fdopen(int(sys.argv[1]),'wb') as stream:
    for i in range(36):
        with np.load(f'{i}.npz',allow_pickle=False) as data:
            raw=dict(data)
        before=digest(raw)
        for a in raw.values(): a.flags.writeable=False
        output=engine.estimate(raw)
        if before!=digest(raw): raise ValueError('modified input')
        if output.shape!=(1630,): raise ValueError('shape')
        stream.write(output.astype('<f8').tobytes())
