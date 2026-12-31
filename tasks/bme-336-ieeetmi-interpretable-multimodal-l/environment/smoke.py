import numpy as np
from preprocess_reg import process

def check():
    k = np.zeros((2,2,10,48,48),complex)
    k[...,0,0] = 2.
    anchors = np.array([[[22,38],[29,20],[14,20]],[[22,17],[22,30],[9,23]]],float)
    data = dict(k=k, prior=np.full((2,10,48,48),2/48),
                sampled=np.ones(k.shape[:-1],bool),
                anchors=anchors, observed=np.broadcast_to(anchors[:,None],(2,2,3,2)).copy(),
                sigma=np.ones((2,2,3)), roi=np.ones((48,48),bool))
    pose, delta = process(data)
    for field, shape in [(pose,(2,2,10,4)),(delta,(2,10,48,48))]:
        assert field.shape == shape and field.dtype.kind == 'f' and np.isfinite(field).all()
    print("Interface OK")

if __name__ == '__main__':
    check()
