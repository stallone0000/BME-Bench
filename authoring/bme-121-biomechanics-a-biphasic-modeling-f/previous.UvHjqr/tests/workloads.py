import numpy as np

names = ['low-band loss','high-band loss','rapid clock','slow clock','thin wall','thick wall']
low = np.array([140,6,.8,3,.025,.30,.0013,0])
high = np.array([280,22,3,7.5,.15,.52,.005,1])
sigma = np.array([.00040,.00085,.005,.000090,.00043])
loads = np.array([.8,2.,4.7,8.1,12.5,16.3,19.6,22.])

def specimen(i, wall):
    f = i//2
    rng = np.random.default_rng(121370+i)
    panel = np.random.default_rng(121370 + i)
    a0, width = panel.uniform([.27,.095],[.38,.145])
    if f==4:
        a0,width=.395,.083
    if f==5:
        a0,width=.253,.157
    a0,width = np.array([a0,width])+rng.uniform(-.002,.002,2)
    n = 16+2*(i%5)
    std = [.04,.10,.08,.07,.09,.055][f]
    c = dict(n=n,a0=a0,b0=a0+width,p_std=std,sigma=sigma.tolist())
    m = low+(high-low)*panel.uniform(.08,.92,8)
    m[-1] = i%2
    if f==4:
        m[0]=265
    m[:7] += rng.uniform(-.04,.04,7)*(high-low)[:7]
    j = np.arange(15)
    p = np.linspace(1.35,18.45,15)*rng.uniform(.972,1.01)+rng.uniform(-.23,.23,15)
    states = wall.sweep(c,m,p)
    q,a,b,mid = states[:,-4:].T
    y = np.column_stack([np.log(a/a0),np.log((b-a)/width),np.log(-2*np.pi*q),
                         (states[:,n//2]-.5*(states[:,0]+states[:,n]))/(b-a),mid])
    order = rng.permutation(j)
    if f==0:
        order = j if not i%2 else j[::-1]
    period = [7.2,8.7,5.,11.,6.4,9.6][f]
    period=np.clip(period+rng.uniform(-.5,.5),5,11)
    # Linear clock speed drift about the centre of acquisition.
    bend = rng.choice([-1,1])*rng.uniform(.014,.023)
    phase = rng.uniform(-np.pi,np.pi,6)
    noise = rng.uniform(1.38,1.45)*np.sin(phase+(-1)**i*2*np.pi*j[:,None]/period+bend*(j[:,None]-7)**2)
    noise += rng.normal(0,.00004,(15,6))
    c['pressure'] = (p[order]+std*noise[:,5].clip(-2.8,2.8)).tolist()
    lost = np.where(order<4 if f==0 else order>=11)[0] if f<2 else rng.choice(j,4,replace=False)
    noise[lost,:5] += rng.choice([-1,1],5)*rng.uniform(10,19,(4,5))
    readings = y[order]+noise[:,:5]*sigma
    drift = rng.uniform(-.012,.012)+(-1)**i*.0098*(j/7-1)
    readings[:,:2] += drift[:,None]
    c['readings'] = readings.tolist()
    for k in rng.choice(j,3+f%3,replace=False):
        c['readings'][k][rng.integers(2,5)] = None
    return c,m
