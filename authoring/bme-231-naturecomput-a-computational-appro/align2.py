import numpy as np,sys
from itertools import permutations
perm=np.array(list(permutations(range(4))))
rng=np.random.default_rng(39391)
b,n,k=192,68,9
r=n//4
frame = np.linalg.qr(rng.normal(size=(b,r,k,4)))[0]
modes = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3.)
coef=rng.normal(size=(b,k,5))
true=rng.random((b,r,4)).argsort(-1)
for common in (.10,.07,.055,.04,.025,0):
 A=np.sqrt(1-common**2)*(modes @ frame[...,:3].swapaxes(-1,-2))+common*frame[...,3][:,:,None,:]
 F=np.take_along_axis(A,true[...,None],2)
 Z=F@coef[:,None]+rng.normal(size=(b,r,4,5))*[.214,.19,.245,.21,.137]
 U=A.sum(2)
 est=np.linalg.solve(U.transpose(0,2,1)@U+.45*np.eye(k),U.transpose(0,2,1)@Z.sum(2))
 print('common',common)
 for it in range(16):
    inner=Z @ (A@est[:,None]).swapaxes(-1,-2)
    score=sum(inner[:,:,j,perm[:,j]] for j in range(4))
    order=perm[score.argmax(-1)]
    if it in (0,1,3,7,15): print(it, np.mean(order==true),np.mean((order==true).mean((1,2))<.9))
    G=np.take_along_axis(A,order[...,None],2).reshape(b,n,k)
    y=Z.reshape(b,n,5)
    err=np.sum((G@est-y)**2,-1)
    gt=(G/(1+err[...,None])).transpose(0,2,1)
    est=np.linalg.solve(gt@G+.06*np.eye(k),gt@y)
