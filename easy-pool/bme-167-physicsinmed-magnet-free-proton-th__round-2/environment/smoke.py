import numpy as np
from worker import run

case = dict(hu=np.zeros((41,31,100),int),vox=np.array([[0,0,62],[0,0,83],[4,0,16]]),
            lab=np.arange(3), couch=np.array([[4.,0.]]), gates=np.array([[400.,1800.]]),
            dwell=np.array([20]), delay=np.array([[80,90]]),ranges=np.array([[62.,66.]]),
            clock=np.array([0.,2000.,4000.]),traces=np.array([[[6.,1.,6.]],[[5.,0.,5.]]]))
case.update(stage=np.zeros(1,int), live=np.ones((2,1),int), origin=np.zeros(1), loss=np.ones((1,2)))
case.update(beta=np.array([[0.1,0.2]]), fill=np.array([8]), capacity=np.array([8]))
if __name__ == '__main__':
    result = run(case)
    assert all(np.isfinite(a).all() for a in result)
    print('Interface OK',*[np.shape(a) for a in result])
