import numpy as np
import sys
sys.path[:0]=['/workspace','/tests']
from phantom import phantom
from acquisition import calibrate
from Connect_gen import AtlasSystem
rng = np.random.default_rng(7)
checks = []
for i in range(12):
    _,s,*_=phantom(i,0,calibrate)
    system=AtlasSystem(s)
    x=rng.normal(size=system.n)
    y=rng.normal(size=(system.T,system.V))
    a=np.vdot(y,system.predict(x))
    b=np.vdot(x,system.adjoint(y))
    checks.append(abs(a-b)/max(1,abs(a),abs(b)))
print('Max relative adjoint discrepancy',max(checks))
assert max(checks)<1.e-10
