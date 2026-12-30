"""One small format check. Numerical quality and operator accuracy are untested."""
import numpy as np
from geometry import setup
from leapCT import CTReconstructor


def fixture():
    a=np.arange(8).reshape(2,4)*np.pi/4+.03
    y=np.zeros((2,4,19))
    data=setup(dict(n=16,angle=a,radius=50.,pitch=1.,spread=.1,
                    y=y,valid=np.ones_like(y,bool),encoder=np.zeros_like(a),
                    sigma=np.full_like(y,.1), epoch=0,
                    reference=np.zeros((2,16,16)),flat=np.zeros(19),
                    memory=np.ones((2,19)),fluence=np.ones_like(a),
                    soft=np.full_like(a,.5),fraction=np.array([.05,.05]),
                    retention=np.array([.2,.7])))
    obj=np.zeros((16,16))
    obj[5:11,5:11]=1.
    for k,m in enumerate(data['rays']):
        y[k]=(m@obj.ravel()).reshape(y[k].shape)
    return data


if __name__=='__main__':
    data=fixture()
    result=CTReconstructor(data).apply_data_consistency(np.zeros((2,16,16)),0)
    for item,shape in zip(result,[(2,16,16),(2,4),(19,),(),()],strict=True):
        assert np.shape(item)==shape and np.isfinite(item).all()
    print('Stage interface OK')
