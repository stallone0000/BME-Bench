"""Cauchy coefficients of direct complex replay against the product-rule verifier."""
from verify import (PANEL_SPECS, solve_ref, PULSES, pulse_matrix, score_replay,
                    ascertainment_weights, check_cache_hard_invariants, decode_H)
from sfs import lift_cm_aux
from sfs.lift import anchor
import numpy as np
from collections import OrderedDict

def coeffs(x, f, c, k, pulses):
    d = x.shape[1]
    coefs = np.zeros((6,4,d,d+1),dtype=complex)
    phases = 0.05*np.exp(2j*np.pi*np.arange(10)/10)
    for u in phases:
        for v in phases:
            mat = np.column_stack((np.eye(d), np.zeros(d)))
            for n in range(6):
                if n:
                    mat = pulses[n-1] @ mat
                j,s = (k,v) if n%2 else (c,u)
                mat = (x[0]+x[j]*s) @ mat
                mat[:,-1] += f[0]+f[j]*s
                obs=mat.copy()
                obs[:,-1]/=mat[:,-1].sum()
                coefs[n] += np.array([1,1/u,1/v,1/(u*v)])[:,None,None]*obs
    return coefs.real/len(phases)**2

def check(family,ns,r,cap,hs):
    ax = OrderedDict(zip('AB',np.add(ns,1)))
    aux=lift_cm_aux(ax,[('A','B'),('B','A')])
    x,f = solve_ref(aux,hs[0][-1])
    d = x.shape[1]
    assert abs(anchor(ns).sum()-1)<1e-14
    h=x+np.random.default_rng(422).normal(scale=0.0002,size=x.shape)
    D,E=ascertainment_weights(*ns)
    pulses=[pulse_matrix(*ns,src,p) for src,p in PULSES]
    expected=score_replay(h,x,f,D,E,pulses)[0]
    actual=np.zeros(5)
    for c,k in [(1,3),(2,4),(3,2),(4,1)]:
        t=coeffs(x,f,c,k,pulses)
        z=coeffs(h,f,c,k,pulses)
        for j in range(4):
            l,e=[(w[0],w[c],w[k],np.sqrt(w[c]*w[k]))[j] for w in (D,E)]
            w=l[:,None]*np.r_[e,1][None,:]
            for n in range(int(j>1),6):
                ref=t[n,j]*w
                err=(z[n,j]-t[n,j])*w
                a=(0,1,1,2)[j]
                b=3+int(j==3)
                actual[a]=max(actual[a],d*np.sqrt(n+1)*np.abs(err[:,:-1]).max()/np.linalg.norm(ref[:,:-1]))
                actual[b]=max(actual[b],np.sqrt(d)*np.abs(err[:,-1]).max()/np.linalg.norm(ref[:,-1]))
    print(family,expected,actual,np.max(np.abs(expected-actual)),flush=True)
    assert np.allclose(actual,expected,rtol=0,atol=1e-9)

for entry in PANEL_SPECS:
    check(*entry)
