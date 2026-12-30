import numpy as np
import torch
from metrics import measure,errors
from utils import peaks,decode
truth=np.array([[100,0],[112,1],[180,0]])
sp=np.array([[106,0],[105,1],[174,0]])
ref=np.ones((2,60,16))
a=measure(ref,ref,sp,truth)
assert (a[2:]==[1,3,1,3,1,2,12,2]).all()
assert np.allclose(errors(a),[0,1/3,1/3,.5,6,.5])
a=measure(ref,ref,np.empty((0,2),int),truth)
assert (errors(a)==[0,1,1,1,7,1]).all()
for isi in [31,32]:
    try:
        measure(ref,ref,np.array([[100,0],[100+isi,0]]),truth)
    except ValueError:
        assert isi==31
    else:
        assert isi==32
for i in [0,1,16,30,32]:
    x=np.full((2,33,2),-100.,dtype='f')
    x[0,max(0,i-1):i+2,0]=12
    x[1,15:18,1]=12
    res=decode(256,np.array([100,105]),x)
    print(i,res)
    if i in (0,32):
        assert len(res)==3
    else:
        assert sorted(map(tuple,res))==sorted([(100+i-16,0),(105,1)])
x=np.full((2,33,1),-100.,dtype='f')
x[0,15:18]=12
x[1,10:13]=12
assert np.array_equal(decode(256,np.array([100,105]),x),[[100,0]])
print("PASS: match boundary, collision boundary, empty detections, ISI, plateaus, overlapping slots, offset alignment")
