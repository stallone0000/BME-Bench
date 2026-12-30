import numpy as np
from verify import make_regime_defs,generate_clip,apply_Se_field,apply_Se_static,build_survival_mask
from windows import WindowBlock
from volume import Volume
from inverse import Filter
rng=np.random.default_rng(5)
p,truth,_,y=generate_clip(34667,make_regime_defs()[0][-1],1,Volume,WindowBlock)
f=Filter(p)
k=f.k
d,h,w,T=p['shape']
f.flip=p['flip'][:,10].copy()
f.mix=p['mix'][:,10]
f.timing=p['timing']
x=rng.normal(size=f.width)*.4
x[f.xm:f.xrf]=f.m0+.023
x[k:k+3]=[.2,.28,-.68]
v=np.arange(d*h*w)
eps=1e-6
def func(x,e):
    spin,ds,new,dn=f.reservoir(x)
    j=f.xg+e*f.j
    val,jac=f.read(e,v,x,spin,ds,True)
    return np.r_[val,new],jac,dn
for e in range(3):
    val,jac,dn=func(x,e)
    num=np.array([(func(x+eps*r,e)[0]-func(x-eps*r,e)[0])/(2*eps) for r in np.eye(f.width)]).T
    rel=np.max(abs(num[:-w,f.cols[e]]-jac))
    print('finite difference',e,rel,np.max(abs(num[-w:,f.spin_cols]-dn)))
    assert rel<1e-6 and np.max(abs(num[-w:,f.spin_cols]-dn))<1e-6
    z=np.arange(w)
    a=np.interp(z-x[k+2],z,f.flip)*(1+.12*np.tanh(x[f.xrf]))
    contrast=100*np.log(x[f.xm:f.xrf]*np.sin(a)/(f.m0*np.sin(.85)))
    spin=np.interp(z+x[k+2],z,contrast)
    delta=x[None,k:k+3].repeat(2,axis=0)
    psi=delta@p['b0_motion'].T+x[k+3:f.xprev]
    warp=np.einsum('tr,rijk->ijkt',psi,p['b0_basis'])
    pe=p['pe_scale'][e]
    A=apply_Se_static(p['anat'],delta,warp,pe)
    coeff=np.stack([x[f.xprev:f.xm],x[:k]],axis=1)
    coeff[:f.split]*=p['te'][e]/30
    F=apply_Se_field(np.einsum('kt,kabc->abct',coeff,p['maps']),delta,warp,pe,f.timing)
    S=np.exp((A[...,1]+F[...,1]+spin)*.01)*(1+pe*np.gradient(warp[...,1],axis=1))
    leak=.35/(1+np.exp(-f.mix[e]-.55*x[f.xh+e]))
    mixed=S*(1-leak)+leak*np.roll(S,(h//2,w//2),(1,2))
    j=f.xg+e*f.j
    expected=(100*np.log(mixed)-p['anat']).ravel()+f.coil@x[j:j+f.j]
    print('simulator',np.max(abs(expected-val[:-w])))
    assert np.max(abs(expected-val[:-w]))<1e-10
# Same random stream and protocol, different future values.
raw=rng.normal(size=y.shape)*12.
base=build_survival_mask(np.random.default_rng(111),raw,p['shift'],.66,Volume,WindowBlock)
raw[...,12:]=rng.normal(size=raw[...,12:].shape)*30.
alt=build_survival_mask(np.random.default_rng(111),raw,p['shift'],.66,Volume,WindowBlock)
print('mask prefix mismatches',np.sum(base[...,:12]!=alt[...,:12]))
print('mask suffix changes',np.sum(base[...,12:]!=alt[...,12:]))
assert np.array_equal(base[...,:12],alt[...,:12])
assert not np.array_equal(base[...,12:],alt[...,12:])
