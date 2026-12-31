import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
sys.path.insert(0, '/workspace')
from syn import pipenet

def load(name):
    return np.load(folder/(name+'.npy'),mmap_mode='r')

def send(value,shape):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind != 'f' or not np.isfinite(arr).all():
        raise ValueError("bad output")
    pipe.write(arr.astype('<f8',copy=False).tobytes())

with open(int(sys.argv[3]),'wb') as pipe:
    G,p,b = load('g'),load('p'),load('b')
    n,k = p.shape[:2]
    spectra = np.empty((n,k,len(G)))
    walks = load('walk')
    for i,j in np.ndindex(n,k):
        result = pipenet.encode(walks[i,j],G,.0005)
        send(result,(len(G),))
        spectra[i,j] = result
    for case in range(int(sys.argv[2])):
        y,x,sigma = load('y'+str(case)),load('x'),float(load('s'+str(case)))
        v,t,m = y.shape
        f,d,w,gain = pipenet.reconstruct(y,b,x,sigma,spectra.copy(),p)
        for value,shape in zip((f,d,w,gain),[(v,),(v,),(v,t,n,k),y.shape]):
            send(value,shape)
