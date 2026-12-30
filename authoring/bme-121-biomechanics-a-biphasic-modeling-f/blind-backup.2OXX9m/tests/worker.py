import json,sys,os
import numpy as np
sys.path.insert(0,os.getcwd())
if sys.argv[1]=='fit':
    import fit
    result=np.asarray(fit.identify(json.load(sys.stdin)))
    if result.shape!=(8,) or result.dtype.kind not in 'iuf':
        raise ValueError()
else:
    import wall
    result=wall.sweep(*json.load(sys.stdin))
print(json.dumps(result.astype(float).tolist(),allow_nan=False))
