import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from phantom import sample
import torch
from imaging import ImageModel

torch.set_num_threads(2)
torch.manual_seed(0)
with TemporaryDirectory() as tmp:
    d = Path(tmp)/'sample-000'
    d.mkdir()
    sample(d,930722,3,0)
    subprocess.run([sys.executable,'-IB','/control/standalone.py',tmp],check=True)
    for k,shape in [('gain',(52,100)),('coeff',(48,52,5))]:
        x=np.fromfile(d/k,dtype='<f8').reshape(shape)
        print('standalone',k,x.shape,x.min(),x.max())
        assert np.isfinite(x).all()
with torch.inference_mode():
    fs,_=ImageModel().eval()({'features':torch.ones((1,224,224,100))*.01})
    print('layer sizes', [tuple(f.shape) for f in fs])
    assert [f.size(-1) for f in fs]==[56,28,14,7]
