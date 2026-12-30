cat >engine.py <<'PY'
import numpy as np
def estimate(f):
    i=(f['dst']@f['src'].T).argmax(1)
    x=f['V'][i]
    y=f['target']
    u,d,v=np.linalg.svd((y-y.mean(0)).T@(x-x.mean(0)))
    R=u@np.diag([1,1,np.linalg.det(u@v)])@v
    return R,y.mean(0)-R@x.mean(0)
PY
python3 -m py_compile engine.py
