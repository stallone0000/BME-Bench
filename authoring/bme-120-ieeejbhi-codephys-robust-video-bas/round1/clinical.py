import json,sys,numpy as np
v=np.stack([np.array([x['epochs'] for x in json.load(open(f))['cases'] if 'epochs' in x]).reshape(6,6,3,6) for f in sys.argv[1:]])
def check(s):
 z=s.max(1)
 print('range',np.round(z.min(0)/.76,5),' >= ',np.round(z.max(0)/.85,5),' variability ',np.round(z.max(0)/z.min(0),4))
for kind in (v.mean(3),v.max(3),(v.mean(3)+v.max(3))/2):
 print('first')
 for f in (.5,.33,.25):
  check(f*kind.max(2)+(1-f)*kind.mean(2))
print('worst-case plus pooled')
for kind in (v.mean(3),v.max(3),(v.mean(3)+v.max(3))/2):
 for f in (.5,.33,.25):
  check(f*kind.max(2)+(1-f)*v.mean((2,3)))
print('strata')
for kind in (v.mean(3),v.max(3),(v.mean(3)+v.max(3))/2):
 for i in (2,3):
  check(kind.reshape(5,6,i,6//i,6).max(2).mean(2))
