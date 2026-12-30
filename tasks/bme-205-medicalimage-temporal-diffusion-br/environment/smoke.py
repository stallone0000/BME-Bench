"""Interface check only. The values in this tiny fixture are arbitrary."""
import numpy as np
import inference


def smoke():
    T,H,W = 6,16,16
    t = np.linspace(0.,1.,T)
    c = dict(tree=np.array([[5.,4.,3.,3.],[6.,7.,3.,2.],[7.,9.,4.,2.]]),
             parent=np.array([0,1]),group=np.array([0,0]),
             pixel=np.array([70,118]),node=np.array([0,1]),value=np.array([1.,1.]),
             ref=np.full((H,W),150.),cine=np.full((T,H,W),150.),
             cal=np.array([3.,12.,.1]),sigma=np.array(3.),
             time=t,phase=np.stack((t,5*t),axis=1))
    try:
        out = inference.predict_sequence(c)
    except NotImplementedError:
        print('Starter imports. Estimator is incomplete.')
        return
    expected = [(4,), (T,2,5), (T,2), (T,H,W), (T,H,W), (T,3)]
    assert len(out)==len(expected)
    for value,shape in zip(out,expected):
        assert value.shape==shape and value.dtype==np.float64
    print('Sequence API shapes and dtypes OK')


if __name__ == '__main__':
    smoke()
