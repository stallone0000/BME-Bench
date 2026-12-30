import numpy as np

names = ['drift','alternating','output_loss','short_course','late_squeeze','mixed_angles']


def course(i):
    k, pair = divmod(i, 2)
    rng = np.random.default_rng(49273061 + 199*i)
    b,h,w,F,r = [(4,5,6,5,5),(5,5,5,4,6),(4,6,6,6,5),
                 (3,6,7,2,4),(5,5,6,8,6),(6,6,6,5,7)][k]
    n = b*h*w
    m = 480 + 120*pair + 60*k
    g = rng.permutation(np.repeat(np.arange(4), [m//3,m//6,m//6,m//3]))
    xyz = rng.uniform(-1,1,(m,3))
    xyz[g==1,0] += 1.25
    xyz[g==2,1] -= 1.4
    xyz[g==3] *= 1.65
    cc = np.exp(rng.normal(-2, .38+.25*pair, m))
    f,y,x = np.indices((b,h,w)).reshape(3,-1)
    a = (f+.24*pair)*np.pi/b
    X,Y,Z = xyz.T[:,:,None]
    dx = (X*np.cos(a)+Y*np.sin(a))*(w-2)*.32 + (w-1)/2-x
    dy = Z*(h-2)*.40 + (h-1)/2-y
    distance = (dx**2+dy**2).reshape(m,b,h*w)
    # Four primary rays per projection, plus a diffuse low rank component
    idx = distance.argsort()[:,:,:4]
    primary = np.zeros_like(distance)
    np.put_along_axis(primary,idx,1/(1+.23*np.take_along_axis(distance,idx,2)),2)
    primary = primary.reshape(m,n)
    primary *= rng.uniform(.88,1.12,(m,n))
    intensity = np.choose(g,[1.22,.475,.525,.355])*rng.uniform(.94,1.06,m)
    intensity[g==0] = 1.22
    primary *= (intensity/primary.sum(1))[:,None]
    L = rng.uniform(.25,1.75,(m,r))
    L /= L.sum(1)[:,None]
    R = rng.uniform(.25,1.75,(r,n))
    R /= R.mean(1)[:,None]
    scatter = (L@R)*(.205/n)
    noise = rng.normal(0,.00145/n**.5,(m,n))
    A = primary+scatter+noise
    assert A.min()>0
    threshold = scatter.max()+abs(noise).max()+1e-6
    u = [2.,2.4,1.8,5.,2.25,3.][k]+pair*.3
    windows = rng.uniform(.92,1.14,(F,b))
    if k==2:
        windows[1] = .65
    if k==4:
        windows[-2:] = [.67]*b
    windows[np.arange(F),np.arange(F)%b] = .56+.04*pair
    case = dict(shape=(b,h,w),region=g,xyz=xyz*20.,cc=cc,fractions=F,
                rx=u*F,cap=1.12*u,windows=windows,rank=r,
                max_gy=u*F*np.array([1.11,.69,.72,.61]),
                mean_gy=u*F*np.array([.54,.576]),
                hot=np.array([.49,.535]),ab=np.array([2.2,3.6]),
                threshold_perc=float(100*threshold/A.max()))
    transfers = []
    for t in range(F):
        gain = rng.uniform(.96,1.065,b)
        if k==2 and t==F-2:
            gain[::2] = .70
        if k==3:
            gain[t] = 1.2
        if k==4 and t>=F-2:
            gain[:] = 1.04
        shift = rng.uniform(-.065,.065,(2,b))
        if k==0:
            shift[0] = (t-2)*.045
        if k==1:
            shift[1] = (-1)**t*.10
        if k==5:
            shift *= 1.7
        sx,sy = shift[:,f]
        T = np.zeros((n,n))
        for ix in range(2):
            for iy in range(2):
                xx = np.clip(x+ix*np.sign(sx),0,w-1).astype(int)
                yy = np.clip(y+iy*np.sign(sy),0,h-1).astype(int)
                T[(f*h+yy)*w+xx,np.arange(n)] += gain[f]*abs(1-ix-abs(sx))*abs(1-iy-abs(sy))
        assert np.allclose(T.sum(0),gain[f])
        transfers.append(T)
    return case,A,transfers
