import resource, sys
sys.path[:0] = ['/tests','/workspace']
import bridge
from hidden_cohorts import REGIME_SPECS, generate_cohort
import numpy as np
c = generate_cohort(REGIME_SPECS[2],3,seed=20261433)
n = c['counts']
print(n.min(),n.max(),n[:104].sum(),n[104:].sum(), c['y'].shape)
b = bridge.evaluate(*(c[key] for key in ['y','dosage','counts','quality']),private=True)
print('RMSE', np.sqrt(np.mean(b*b)))
for who in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]:
    print('parent' if who==0 else 'worker',resource.getrusage(who).ru_maxrss/1024)
