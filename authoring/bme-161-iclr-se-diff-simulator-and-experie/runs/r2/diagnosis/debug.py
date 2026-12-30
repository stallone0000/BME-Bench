from workloads import *
from utils import calibration as cal
for i in (36,50):
 prev=None
 mem=np.empty(0)
 for d in generate_subject('Axis excursion',i)['visits']:
  data=dict(d,previous=prev,memory=mem)
  options=cal.identify(data,prev)
  results=[(cal._track(data,m),k) for m in options for k,perm in enumerate(PERM_TUPLES) if np.array_equal(m,cal.mix(perm,d['bias']))]
  (s,out),k=min(results,key=lambda x:x[0][0])
  prev=out[:5]
  mem=out[5]
  print(i,d['epoch'], d['perm_idx'],k,[(round(score),p) for (score,_),p in results], np.sqrt(np.mean((render(prev,d['u_q'],d['phase_q'])-d['V_true'])**2)))
