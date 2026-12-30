"""Check the serializer boundary and each scorer using hand-computed probabilities."""
import sys
sys.path.insert(0,'/tests')
import numpy as np
from grade import measure
from suite import batch

freq=np.array([[.95,.05],[.1,.9]])
copies=np.array([[1,1],[0,1],[1,0],[0,1]])
src=np.array([1,3,2])
truth=[(freq,copies,src)]
perfect=np.vstack((np.eye(4)[src],np.eye(2)[copies].reshape(4,4)))

def score(p):
    buf=''.join(' '.join(str(x) for x in row)+'\n' for row in p).encode()
    return measure(buf,truth)

s,c=score(perfect)
np.testing.assert_array_equal(s,0)
np.testing.assert_array_equal(c,[3,3,2,4,6])
alternate=perfect.copy()
alternate[0]=[0,.3,0,.7]
alternate[3]=[1,0,0,1]
s,c=score(alternate)
np.testing.assert_allclose(s,[.98,-np.log(.3),-np.log(.3),2.,4.])
for bad in (np.inf,np.nan,1.05,-.5,.99998):
    p=perfect.copy()
    p[0,1]=bad
    try:
        score(p)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted invalid probability')
try:
    score(perfect[1:])
except ValueError:
    pass
else:
    raise AssertionError('missing row')
for i in range(12):
    raw,t=batch(777441,i,2)
    assert raw==batch(777441,i,2)[0]
    assert raw!=batch(777442,i,2)[0]
    for f,c,z in t:
        L,H=f.shape
        for member,labels in zip(c[[[0,1],[2,3],[0,2]]],np.split(z,3)):
            assert (member[:,labels//H]==labels%H).any(0).all()
print("Passed perfect and perturbed scores, malformed outputs, seeded repeatability and inheritance checks.")
