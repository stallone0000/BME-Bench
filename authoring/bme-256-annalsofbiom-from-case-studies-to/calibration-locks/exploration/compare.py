import json, numpy as np
from itertools import combinations
P=np.array([9.04,2.10,20.,.01402,.00918,.760])
Y=[]
for f in ('dev1','fresh1','strong_competent_baseline'):
 s=np.array([json.loads(x)['values'] for x in open(f+'.log') if x.startswith('{"regime')])/P
 Y.append(s)
Y=np.array(Y)
for i,j in combinations(range(6),2):
 a=np.sqrt((Y[:,:,i]**2+Y[:,:,j]**2)/2)
 m=a.max(axis=1)
 lim=m[:2].max()/.84
 print(i,j,round(lim,3),np.round(1-m[:2]/lim,3),np.where(a[2]>lim)[0])
