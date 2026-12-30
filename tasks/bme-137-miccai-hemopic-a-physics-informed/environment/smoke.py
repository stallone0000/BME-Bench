import numpy as np
from pipeline import report
B, R, T = 1, 4, 48
curve = np.maximum(0, 1-abs(np.arange(T)-8)/4)
data = dict(scan=np.broadcast_to(curve*.4,(B,R,2,T)).copy(),
            panel=np.tile(curve,(B,40,1)), reset=np.array([.2,1.9,2.6]),
            dt=np.array(1.), lag=np.full((B,R),4), psf=np.zeros((B,R,2,T,2)),
            prior=np.tile([45.,4.,2.,.3],(B,R,1)), sigma=np.array(.005))
try:
    result = report(data)
except NotImplementedError:
    print("Imports OK. Extensions pending.")
else:
    for key, value in result.items():
        assert np.isfinite(value).all() and value.dtype == np.float64
        print(key, value.shape)
