import json,sys,numpy as np
v=np.stack([np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x]).reshape(6,6,3,6) for f in sys.argv[1:]])
def check(s):
 z=s.max(1)
 print('range',np.round(z.min(0)/.76,5),' >= ',np.round(z.max(0)/.85,5),' variability ',np.round(z.max(0)/z.min(0),4))
big=np.maximum(v.mean(2).max(2),v.mean(3).max(2))
for f in (1/4,1/3,.4,.45,.5):
 print(f)
 check((1-f)*v.mean((2,3))+f*big)
