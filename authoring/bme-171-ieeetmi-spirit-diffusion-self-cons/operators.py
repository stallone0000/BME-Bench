"""Private regression checks, run in the built task container."""
import sys
sys.path[:0] = ['/workspace','/tests']
from phantom import make
from utils import fft, ifft, orthogonal_csm, phase_field
from src.calibrate import CalibrateRSC, calibrate
from sde_lib import Flow
from types import SimpleNamespace
import numpy as np

rng = np.random.default_rng(99173)

def check(what, value, tol=2e-12):
    print(what, value)
    assert value < tol

def error(u, v):
    return np.linalg.norm(u-v) / np.linalg.norm(v)

s, (truth, k, mag, roi, poses) = make(4,0,10011)
s = SimpleNamespace(**s)
c,n,w = k.shape
cal = CalibrateRSC(s.data,s.nacs)
def random():
    return rng.normal(size=k.shape) + 1j*rng.normal(size=k.shape)
a,b = random(),random()
check('F',error(fft(truth),k))
check('F*',error(ifft(fft(a)),a))
check('receiver adjoint',abs(np.vdot(cal.forward(a), b) - np.vdot(a, cal.adjoint(b))) / abs(np.vdot(cal.forward(a), b)))
check('normal', error(cal.normal(ifft(a)),ifft(cal.adjoint(cal.forward(a)))))
check('quadratic',abs(np.vdot(ifft(a),cal.normal(ifft(a))) / np.vdot(cal.forward(a),cal.forward(a))-1))
i = (n-s.nacs)//2
G=calibrate(s.data[:,i:i+s.nacs,i:i+s.nacs].transpose(1,2,0),(5,5),.012)
direct = -a.copy()
for dy in range(-2,3):
    for dx in range(-2,3):
        direct += np.einsum('oi,ihw->ohw',G[:,:,dy+2,dx+2],np.roll(a,(-dy,-dx),(1,2)))
check('correlation',error(direct,cal.forward(a)))
P = lambda x: orthogonal_csm(s.nominal,x)
check('projector',error(P(P(a)),P(a)))
obs = k*phase_field(s.labels,poses)
noise = (obs-s.data)[:,s.labels>=0]
check('component sigma relative error', abs(noise.std()/(np.sqrt(2)*s.noise)-1),.04)
engine = Flow(s)
x,p = engine.run()
engine.cal.normal = lambda u: 0*u
x2,p2 = engine.run()
diff = error(x2,x)
print('relative change removing normal',diff)
assert diff>1e-3
