import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
import torch
from decoder import Decoder
from grade import score, metrics, check_core

check_core()
one = np.array([[1,3,10,10,20,20],[1,4,10,10,20,20]],float)
assert np.all(metrics(score(one,one,.7))==0)
wide = one.copy()
wide[:,4]=110
assert score(wide,one,.7)[10:12].tolist()==[1,1]
try:
    score(np.vstack((one,one+[1,0,0,0,0,0])),one,.7)
except ValueError as e:
    assert 'duplicate tissue' in str(e)
else:
    raise AssertionError
torch.manual_seed(0)
with torch.inference_mode():
    net = Decoder().eval()
    args=(np.zeros((60,60),np.float32),np.array([[27,28,9,10,.8]],np.float32),(.8,.8,2.),.8)
    y = net(*args)
    q = y[2][None].clone()
    q[:,:,0]-=2
    p = y[3][None].clone()
    p[:,:,0]=torch.logit(q[:,:,0]/60)
    coupled = net(*args,q,p)
    assert torch.allclose(coupled[0][1:],y[0],atol=1e-5)
    assert 25.1<coupled[2][0,0]<27
    print('Mask test, track x',float(coupled[2][0,0]),'detection x',float(coupled[2][1,0]))
    empty=(args[0],np.empty((0,5),np.float32),*args[2:])
    assert net(*empty,q,p)[0].shape==(1,4)
print('identity, strict IoU boundary, duplicate, empty detection, mask checks passed')
