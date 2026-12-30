import numpy as np

# sector count, sector span, population, phase period, excursion, setup,
# patch opacity, acceleration, pulse scale, pitch, candidate count
REGIMES = {
    'rapid_breathing': (8,17,96,2.31,4.6,1.2,.29,.6,1.,2.,18),
    'dense_interface': (9,16,128,4.61,2.3,2.8,.32,.55,.88,2.,22),
    'moving_shadow': (10,16,112,3.85,3.2,1.5,.65,.52,.92,2.,25),
    'slow_gantry': (8,19,144,5.16,2.8,1.6,.34,.32,1.,2.25,24),
    'pulse_surge': (9,18,120,3.25,3.6,1.8,.37,.68,1.28,1.9,28),
    'wide_arc': (12,18,192,3.63,3.4,2.,.42,.56,1.,1.65,40)
}

def phantom(i):
    name=list(REGIMES)[i//2]
    s,h,m,period,amp,err,opacity,acc,scale,pitch,k=REGIMES[name]
    rng=np.random.default_rng(837413+i)
    a=s*h
    theta=np.arange(a)[:,None]*np.deg2rad(pitch)
    phase=np.arange(8)[:,None,None]*np.pi/4
    x,y,z=rng.uniform(-1,1,(3,m))
    u=x*np.cos(theta)+y*np.sin(theta)
    v=y*np.cos(theta)-x*np.sin(theta)
    mid=140+5*np.cos(2*theta)+2*np.sin(theta)
    wave=np.sin(phase+theta+.4*z) + .27*np.sin(2*phase-theta+v)
    depth=mid+7*u+3*z+amp*wave+1.25*np.sin(3*v+theta)
    if name=='dense_interface':
        depth+=3*np.tanh(6*v+wave)
    delta=err*(1+.28*u+.12*wave)
    wet=np.stack([depth-delta,depth,depth+delta])
    shadow=np.exp(-((v-.55*np.sin(3*theta+phase))/.37)**2)
    q=.025+.06*(1+np.cos(5*theta+z+phase))+opacity*shadow
    if i%2:
        q=np.where((v>.9)&(wave>.7),1.,q)
    mu=rng.integers(51,88,a)
    if name=='pulse_surge':
        mu[::7]+=60
    mu=np.rint(scale*mu).astype(np.int64)
    spots=rng.integers(44,106,a)
    windows=[]
    for sector in range(s):
        options=[]
        for j in range(k):
            n=7+j%5
            start=sector*h+int(rng.integers(h-n))
            center=round(float(mid[start+n//2,0]))+int(rng.integers(-3,4))
            offset=np.arange(n)
            ranges=center+2*(n-1)-4*offset
            ranges[1:-1:2]+=rng.choice([-1,1],size=(n-1)//2)
            options.append((start,ranges))
        windows.append(options)
    goal=(1.55 if name!='moving_shadow' else 1.4)*s
    return dict(windows=windows,pitch=pitch,spots=spots,mu=mu,
                machine=dict(v_max=5.,a_max=acc,a_min=-acc,j_max=.5),
                window=1.38,levels=16,up=5.5,down=.6,wet=wet,obstruction=q,
                period=period,phase0=float(rng.random()),band=8.,goal=goal,
                floor=.85*s,limits=LIMITS[name][i%2])

LIMITS={
    'rapid_breathing': [[0.0251, 0.0079, 0.78, 65.0], [0.041, 0.0165, 0.91, 66.0]],
    'dense_interface': [[0.0688, 0.03, 1.01, 74.0], [0.0639, 0.074, 1.27, 68.0]],
    'moving_shadow': [[0.0603, 0.0283, 3.29, 81.0], [0.0752, 0.0343, 3.64, 82.0]],
    'slow_gantry': [[0.0595, 0.0405, 1.04, 86.0], [0.0497, 0.0268, 1.24, 80.0]],
    'pulse_surge': [[0.0268, 0.0206, 1.17, 91.0], [0.0562, 0.0369, 1.51, 89.0]],
    'wide_arc': [[0.1197, 0.0744, 2.21, 106.0], [0.1163, 0.0635, 2.61, 96.0]],
}
