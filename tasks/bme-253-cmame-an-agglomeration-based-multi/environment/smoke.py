"""One synthetic shape check. No reconstruction accuracy test."""
import tempfile
import subprocess
import numpy as np
import sheet
from estimate import recover

n,b=8,2
with tempfile.TemporaryDirectory() as d:
    subprocess.run(['g++','-std=c++17','-O2','transfer.cc','-o',d+'/probe'],check=True)
    raw=subprocess.check_output([d+'/probe',str(n)])
    blocks=np.frombuffer(raw,dtype=np.float64).reshape(n*n,4,4)
    assert np.isfinite(blocks).all()
z=np.zeros((4*n*n,b))
q=recover(n=n,dt=.0002,rx=.2,ry=.2,blur=.7,noise=.008,sites=1,
          u=z,w=z.copy(),frames=np.zeros((3,n*n,b)))
assert q.dtype==np.float64 and q.shape==(n*n,b)
assert np.all((0<=q)&(q<=.8))
print('Interface OK')
