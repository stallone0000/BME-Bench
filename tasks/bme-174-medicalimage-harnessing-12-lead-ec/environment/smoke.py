"""One tiny interface check. The dummy arrays carry no fit information."""
import numpy as np
from pipeline import reconstruct


def smoke():
    xyz = np.vstack((np.zeros((1,3)),np.eye(3)))
    case = dict(xyz=xyz, tet=np.arange(4).reshape(1,4),
                axes=np.tile(np.eye(3),(4,1,1)), vc=np.column_stack((xyz,xyz[:,0])),
                speed=np.ones(3), ghost=np.array(1.),
                electrode=np.arange(30.).reshape(10,3)+5.,
                template=np.array([200.,300.,1.,0.,0.,0.]),
                reserve=np.full(4,40.), basis=np.ones((4,37)),
                lat=np.zeros((5,4),int), time=np.arange(150,551,5),
                level=np.linspace(0.,1.,5), table=np.zeros((101,600)),
                scale=np.array(1.), observed=np.zeros((4,8,81)),
                mix=np.eye(8), sigma=np.ones((4,8)), rho=np.array(.5))
    result = reconstruct(case)
    assert isinstance(result,tuple) and len(result)==3
    for arr,shape in zip(result,((4,),(4,),(5,8,81))):
        assert isinstance(arr,np.ndarray) and arr.dtype==np.float64
        assert arr.shape==shape and np.isfinite(arr).all()
    print('Interface OK')


if __name__=='__main__':
    smoke()
