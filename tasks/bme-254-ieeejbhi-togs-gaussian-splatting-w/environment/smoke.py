"""Single interface check with blank frames. No accuracy check."""
import numpy as np
from driver import reconstruct

n = 6
cam = np.eye(4)
cam[2,3] = cam[3,0] = 100
cam[3,3] = 0
scan = dict(xyz=np.column_stack([np.arange(n)-2.5,np.zeros((n,2))]),
            scale=np.ones((n,3)),rotation=np.tile([1.,0,0,0],(n,1)),
            branch=np.zeros(n,np.int64),base=np.full(n,.018),
            camera=np.tile(cam,(3,1,1)),time=np.linspace(0,1,3),
            image=np.zeros((3,16,16)),knots=np.linspace(0,1,10))

if __name__=='__main__':
    p,r,s = reconstruct(scan)
    for a,shape,lo,hi in [(p,(n,10),0,.8),(r,(1,),.6,1.4),(s,(3,2),-2,2)]:
        assert isinstance(a,np.ndarray) and a.dtype==np.float64 and a.shape==shape
        assert np.all((lo<=a)&(a<=hi))
    print('Interface OK')
