import sys
import numpy as np
sys.path.insert(0,'/workspace')
from driver import reconstruct

for name in sys.stdin:
    with np.load(name.strip()+'.npz',allow_pickle=False) as block:
        data = dict(block)
    p,r,s = reconstruct(data)
    shapes = [(len(data['xyz']),len(data['knots'])),(int(data['branch'].max())+1,),
              (len(data['time']),2)]
    with open(name.strip()+'.bin','wb') as out:
        for value,shape in zip((p,r,s),shapes):
            if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype!=np.float64:
                raise ValueError('Expected float64 array '+str(shape))
            value.tofile(out)
    print('done',flush=True)
