import sys
sys.path[:0]=['/tests','/workspace']
import pipeline,numpy as np
from experiment import batch
worst=np.zeros(2)
for i,k in np.ndindex(12,5):
    data,(a,p,c,m)=batch(i,k)
    pipeline.recover_input=lambda data:a
    pipeline.fit_scan=lambda data,arterial:p
    got=pipeline.report(data)
    worst=np.maximum(worst,[np.max(abs(got['states']-c)),np.max(abs(got['maps']-m))])
print('Maximum state and map differences',worst)
assert worst.max()<1e-8
