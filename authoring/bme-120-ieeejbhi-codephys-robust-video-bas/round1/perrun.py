import json,sys,numpy as np
v=np.stack([np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x]).reshape(6,6,3,6) for f in sys.argv[1:]])
def check(s):
 z=s.max(1)
 print('range',np.round(z.min(0)/.76,5),' >= ',np.round(z.max(0)/.85,5),' variability ',np.round(z.max(0)/z.min(0),4))
for kind in (v.mean(3),):
 a=(kind.max(2)+kind.mean(2))/2
 print(a.max(1))
 print(1-a.max(1)/[.155,.35,.095,.144,.0755,.7])
