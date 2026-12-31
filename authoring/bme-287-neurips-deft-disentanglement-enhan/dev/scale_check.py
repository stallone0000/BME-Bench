"""A change of amplifier units must not change inferred gains."""
import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
from estimator import estimate
from stress import specs,generate_cohort

for spec in specs(8192):
    data=generate_cohort(spec,k_cal=48,b_query=24)
    eeg,maps=data['query_eeg'],data['query_maps']
    z,v=estimate(eeg,maps)
    z2,v2=estimate(4*eeg,maps)
    # Ignore coordinates subject to explicit physical power floors.
    valid=(v<.1)&(z> -1.5)
    error=np.max(abs((z2-z)[valid]-np.log(4)))
    print(spec.name, valid.sum(),error)
    assert error<1e-7
