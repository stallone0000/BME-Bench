from types import SimpleNamespace
from grade import generate_sample, forward_simulate, REGIME_CONFIGS
import inverse
import numpy as np

rng=np.random.default_rng(7136)
for i,cfg in enumerate(REGIME_CONFIGS):
    scan=generate_sample(i,304332+i)
    o=scan['optics']
    h,w=o['mask'].shape
    shift=np.stack([o['track'],o['strain']])
    A,E=np.split(scan['truth']['P'],2)
    lamp=scan['truth']['G']
    white=scan['white'].astype(float)
    dark=scan['dark'][:,None]
    data=scan['raw']-dark
    weight=(scan['raw']<1023)/o['sd']
    psf=np.stack([o['psf'],o['back_psf']])
    def loss(im,d,beta):
        g=np.zeros_like(im)
        m=np.zeros_like(d)
        L=np.zeros((2,w,100))
        flux=white.copy().reshape(2,h,w,100)
        flux*=lamp
        flux[1]*=np.exp(o['pilot'][:,None]*o['filter'])
        flux*=np.exp(beta[:,None])
        f=inverse.evaluate(h,w,float(o['turn']),9.,float(o['lag']),float(o['survival']),
                         im,d,flux,data,weight,psf,o['retention'],o['glow'],o['offset'],g,m,L)
        return f,g,m,L
    rate=-np.log(E[...,2]/A[...,2])
    change=A[...,2]*(1-np.exp(-rate*(o['times'][:,None]**o['power'])))
    image=np.exp(-(A+change[...,None]*np.array([0.,0.,-1.,1.,0.]))@o['basis'].T)
    ideal=forward_simulate(A,E,lamp,o['basis'],white,dark,o['times'],shift[0],*psf,
                           o['retention'],o['turn'],o,shift[1],o['pilot'])
    e2=((ideal-scan['raw'])*weight)**2
    expected=(.5*e2/(1+e2/81)).sum()
    args=[image,shift,np.zeros((2,w,100))]
    f,*gradient=loss(*args)
    print(cfg['name'],'relative cost error',abs(f/expected-1))
    assert abs(f/expected-1)<1e-10
    for j,g in enumerate(gradient):
        v=rng.normal(size=g.shape)
        def trial(e):
            x=args.copy()
            x[j]=args[j]+e*v
            return loss(*x)[0]
        eps=1e-6
        rel=(trial(eps)-trial(-eps))/(2*eps)/np.sum(g*v)-1
        print('adjoint',j,rel)
        assert abs(rel)<2e-5
    # Check the parameterization, two priors and all chain rules together.
    def check(fun,x,args,**kw):
        value,jac=fun(x,*args)
        v=rng.normal(size=x.shape)
        step=1e-4
        num=(fun(x+step*v,*args)[0]-fun(x-step*v,*args)[0])/(2*step)
        rel=num/(jac@v)-1
        print('joint',rel)
        assert abs(rel)<2e-5
        return SimpleNamespace(x=x)
    inverse.minimize=check
    inverse.reconstruct(SimpleNamespace(raw=scan['raw'],optics=o,calibration=SimpleNamespace(
                        white_image=white,dark_image=dark)))
