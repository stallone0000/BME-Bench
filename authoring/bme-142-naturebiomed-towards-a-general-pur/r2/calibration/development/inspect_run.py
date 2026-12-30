import numpy as np
from verify import make_regime_defs,generate_clip,score_clip
from windows import WindowBlock
from volume import Volume
from inverse import Filter
def check(s):
 p,tr,atlas,y=generate_clip(s,make_regime_defs()[0][-1],s%2,Volume,WindowBlock)
 f=Filter(p)
 B,N=np.zeros((2,*y.shape[1:]))
 rows=[]
 for t in range(y.shape[-1]):
    x=f.step(t,y[...,t])
    B[...,t]=(f.maps[:,1:1+f.split]@x[:f.split]).reshape(f.shape)
    N[...,t]=(f.maps[:,1+f.split:]@x[f.split:]).reshape(f.shape)
    err=lambda A,key:np.sqrt(np.mean((A[...,t]-tr[key][...,t])**2))
    d=f.mean[f.d:f.m]
    rows.append(np.r_[t,err(B,'B'),err(N,'N'),d,tr['delta_true'][t],f.mean[f.rf:]])
 sc=score_clip(B,N,p,tr,atlas)
 return sc, np.array(rows)
a=[]
for i in range(50):
 sc,v=check(20481700+i)
 a.append((sc['bold'],i,v))
print([(round(s,3),i) for s,i,v in sorted(a)])
for _,i,v in sorted(a)[-3:]:
 print(i,np.round(v,2))
