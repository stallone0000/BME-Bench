import sys
sys.path[:0]=['/workspace','/tests']
from acquisition import bracelet
from pipeline import Stream, Session, vector
from grade import sums,check_sources
import numpy as np

check_sources()
data = np.zeros((72,38),dtype='>i2')
data[:,32:]=1234
data[71,0]=1000
a = bracelet(data.tobytes())
assert np.count_nonzero(a)==1 and abs(a[-1,0]-.286)<1e-6
# Mains disabled to isolate geometry, column boundary and sample origin.
s=Stream(0)
out=s.push(data.tobytes())['emg']
expected=np.zeros((32,360))
expected[[1,15,16],-1]=.286/4
expected[0,-1]=.286/8
assert np.allclose(out,expected,atol=1e-8)
for i in range(1,6):
    expected=np.pad(expected[:,72:],((0,0),(0,72)))
    assert np.allclose(s.push(bytes(data.nbytes))['emg'],expected,atol=1e-8)
assert np.count_nonzero(expected)==0
# Independent masks and hard actuator rejection probes.
guide=np.zeros((12,4))
guide[1:9,0]=.25
y=np.zeros((12,2,4))
q=sums(guide,y)
assert q[:,1].tolist()==[4,104,1,1,4] and q[0,0]==.25 and q[1,0]==4.
for u in [np.full((12,4),.21),np.full((12,4),-1e-6),
          np.minimum(np.arange(12)[:,None]*.1,.7)*np.ones(4),np.full((12,4),np.nan)]:
    y[:,0]=u
    try: sums(guide,y)
    except ValueError as e: assert str(e) in ('drive safety','non-finite')
    else: raise AssertionError()
y[:,0]=0
y[0,1,0]=.01
try: sums(guide,y)
except ValueError as e: assert str(e)=='servo mismatch'
else: raise AssertionError()
print('Protected paths, packet geometry, 360-sample queue, scoring masks, range, slew, aggregate drive, finite and servo checks passed.')
