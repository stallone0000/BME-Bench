import numpy as np
from physics import reference as sweep

# Reference geometry, mesh, material parameters, coupling, damaged frames in acquisition order
suite = [
(.31,.42,20, 210, 9,1.5,4.8,.087,.40,.0028,1,[0,5,13]),
(.35,.46,16, 245,18,2.6,6.4,.118,.36,.0019,0,[2,8,9,14]),
(.28,.41,24, 172, 8,1.2,3.8,.056,.48,.0041,0,[0,1,11,12]),
(.37,.48,20, 195,12,2.3,5.5,.138,.34,.0037,1,[3,9,12,14]),
(.30,.39,16, 265,16,1.8,4.2,.096,.46,.0022,1,[1,2,10]),
(.29,.43,24, 158, 7,2.8,6.1,.112,.37,.0031,0,[0,4,5,13]),
(.32,.415,20, 202,14,1.05,3.4,.044,.44,.0016,1,[2,3,7,14]),
(.36,.50,16, 226,10,2.4,7.1,.126,.33,.0045,0,[0,1,6,10]),
(.30,.42,24, 182,20,1.4,5.1,.077,.49,.0035,1,[1,4,11,13]),
(.33,.44,16, 255, 8,2.2,4.1,.048,.42,.0026,0,[0,7,12,14]),
(.34,.47,24, 191,13,2.7,6.7,.133,.47,.0018,1,[1,8,13]),
(.315,.45,20, 232,11,1.9,3.2,.101,.35,.0043,0,[0,3,9,14])]
def readings(case,x):
    n=case['n']
    a,b=x[:,-3],x[:,-2]
    return np.c_[np.log(a/case['a0']),np.log((b-a)/(case['b0']-case['a0'])),
                 np.log(-2*np.pi*x[:,-4]),(x[:,n//2]-.5*(x[:,0]+x[:,n]))/(b-a), x[:,-1]]
def setup(i):
    a,b,n,*rest = suite[i]
    return dict(n=n,a0=a,b0=b), np.array(rest[:-1]),rest[-1]
def problem(i):
    case,m,bad=setup(i)
    rng=np.random.default_rng(137311+757*i)
    count=15
    pressure=np.linspace(1.2,18.6,count)+rng.uniform(-.35,.35,count)
    # Distinct quasi-static acquisition histories
    if i%3==1:
        pressure[::2]=pressure[::2][::-1]
    if i%3==2:
        pressure=pressure[rng.permutation(count)]
    p_std=rng.uniform(.045,.095)
    sigma=np.array([.00045,.0012,.0055,.00011,.00065])*rng.uniform(.78,1.22,5)
    order=np.argsort(pressure)
    x=sweep(case,m,pressure[order])[order.argsort()]
    raw=readings(case,x)
    bias=rng.uniform([-.009,-.008],[.009,.008])
    raw[:,:2]+=(bias[0]+bias[1]*np.linspace(-1,1,count))[:,None]
    raw+=sigma*rng.standard_normal(raw.shape)
    pobs=pressure+p_std*np.clip(rng.normal(size=count),-2.8,2.8)
    # Coherent fouling, off-axis sectioning, or misregistered fiducials.
    modes=np.array([[1,2,12,-3,6],[10,-12,3,4,-3],[-3,4,1,11,-9],
                    [5,6,-9,-6,7]])
    sign=(-1)**(i//2)
    for j in bad:
        raw[j]+=sign*modes[i%4]*sigma*rng.uniform(.85,1.6,5)
    readings_list=raw.tolist()
    for j in range(count):
        if rng.random()<.55:
            readings_list[j][int(rng.integers(2,5))]=None
    case.update(pressure=pobs.tolist(),p_std=p_std,sigma=sigma.tolist(),readings=readings_list)
    return case,m
