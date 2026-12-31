"""The workspace sees measurements and produces candidate calibrations."""
import sys
import numpy as np
sys.path.insert(0,'/workspace')
from td_mechHyp import MisfitTD, predict


def run(name):
    with np.load(name+'.npz',allow_pickle=False) as f:
        s = dict(f)
    z = MisfitTD(s).calibrate()
    b = len(s['initial'])
    if not isinstance(z,np.ndarray) or z.dtype != np.float64 or z.shape != (b,33):
        raise ValueError('calibrate must return float64[B,33]')
    with open(name+'.out','wb') as out:
        z.tofile(out)
        for m in (0,1):
            pars = z[:,m*16:(m+1)*16]
            fields = s['mean']+np.einsum('bijk,bk->bij',s['modes'],pars)
            y = predict(s['initial'],s['times'],fields,bool(m))
            if y.shape != (b,5,64,3) or y.dtype != np.float64:
                raise ValueError('predict must return float64[B,5,64,3]')
            y.tofile(out)


for name in sys.argv[1:]:
    run(name)
