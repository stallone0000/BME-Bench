import sys
sys.path.insert(0,'/task/tests')
import bench as b, numpy as np
def check(c,m,p):
 assert .25<=c['a0']<=.4 and .08<=c['b0']-c['a0']<=.16
 assert (np.array(m[:7])>=[140,6,.8,3,.025,.30,.0013]).all() and (np.array(m[:7])<=[280,22,3,7.5,.15,.52,.005]).all()
 if len(p)==15:
  assert .8<=min(p)<=2 and 17<=max(p)<=19
 else:
  assert .8<=min(p) and max(p)<=22
 return (np.zeros((len(p),5)),)
b.fields=check
for seed in [387451,93207151]:
 b.SEED=seed
 for i in range(12): b.specimen(i)
 print(seed,'OK')
