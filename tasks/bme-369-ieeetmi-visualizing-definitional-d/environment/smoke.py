"""One interface check on a tiny flat patch, with arbitrary dummy arrays."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import savemat

rng=np.random.default_rng(11)
xyz=np.c_[np.indices((4,4)).reshape(2,-1).T,np.zeros(16)]*8.
a=np.array([0,1,2,4,5,6,8,9,10])
faces=np.c_[a,a+4,a+1]+1
H=np.tile(np.array([[-1,-2**.5,-1],[1,.5**.5,0],[0,.5**.5,1]])/8,(9,1,1))
beam=rng.normal(size=(6,16,3))
beam/=np.linalg.norm(beam,axis=-1,keepdims=True)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'patch.mat'
    savemat(path,dict(xyz=xyz,faces=faces,H=H,beam=beam,
                     meanU=-.1*xyz,modes=.03*rng.normal(size=(16,3,12)),
                     focal=.02*rng.normal(size=(16,3,4,2)),drift=np.ones((16,4))*.01,
                     block=np.tile(np.repeat([1,2],8),(6,1)),
                     y=rng.normal(size=(8,6,16)),sigma=np.ones((8,6,16))))
    code=f"""addpath core; [U,S,D]=process('{path}');
    assert(isequal(size(U),[8 16 3]) && isequal(size(S),[8 9 3]) && isequal(size(D),[8 9]));
    assert(all(isfinite([U(:); S(:); D(:)])));"""
    subprocess.run(['octave-cli','-qf','--eval',code],check=True)
print('Interface OK')
