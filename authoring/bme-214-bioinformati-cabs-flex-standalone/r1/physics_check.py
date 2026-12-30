"""Private sensitivity and conservation checks for the two-pass model."""
import numpy as np
from pipeline import fractions
from cluster import responses

rng=np.random.default_rng(232022)
worst_balance=worst_derivative=worst_reconstruction=0.
for count in (8,28,90):
    for S in range(2,7):
        b=np.exp(rng.uniform(-4,2,(S,count)))
        b[S//2]=1
        w=rng.uniform(.4,1,count)
        w/=w.sum()
        w0=w.copy()
        p,a=fractions(w,b)
        for l,L in enumerate(a):
            alpha=.35 if l<S else .48
            h=1/(1+np.exp(-L)/b[l%S])
            worst_balance=max(worst_balance,abs(w@h-alpha*w.sum()))
            w*=1-h
        rho=np.repeat([.35,.48],S)
        incoming=np.r_[1,np.cumprod(1-rho)]
        absolute=np.r_[incoming[:-1]*rho,incoming[-1]]
        worst_reconstruction=max(worst_reconstruction,np.max(np.abs(absolute@p-w0)))
        tangent=rng.normal(size=count)
        tangent-=tangent.mean()
        tangent/=np.linalg.norm(tangent)
        eps=1e-6
        plus,u=fractions(w0+eps*tangent,b)
        minus,v=fractions(w0-eps*tangent,b)
        for l,(m,J,z,dz) in enumerate(responses(w0,b)):
            assert np.max(np.abs(p[l]-m))<1e-9
            worst_derivative=max(worst_derivative,np.max(np.abs((plus[l]-minus[l])/(2*eps)-J@tangent)))
            if l<2*S:
                worst_derivative=max(worst_derivative,abs((u[l]-v[l])/(2*eps)-dz@tangent))
        rev,d=fractions(w0,b[::-1])
        if not np.all(b==1):
            assert np.max(abs(rev[-1]-p[-1]))>1e-9 or S==2
assert worst_balance<1e-12 and worst_reconstruction<1e-12 and worst_derivative<1e-6
print('Maximum mass balance, reconstruction and directional derivative discrepancies')
print(worst_balance,worst_reconstruction,worst_derivative)
