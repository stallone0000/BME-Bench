import numpy as np
from scipy.ndimage import gaussian_filter1d

T=np.arange(960)
# mean period, respiratory modulation, alternans, shared outage count and duration,
# ordinary noise scale, coherent local artifact size, drift profile
profiles={
 'tachycardia': (36,.04,.02,5,6,1,3,0),
 'slow': (56,.03,.03,5,7,.9,3,1),
 'respiratory': (39,.075,.02,5,6,1,3,2),
 'alternans': (41,.03,.105,6,6,1,3,3),
 'clock_reversal': (39,.04,.04,5,7,1,4,4),
 'saturation_edge': (45,.04,.02,5,6,1,3,5),
 'low_light': (38,.05,.02,4,6,1.55,3,2),
 'wrist_motion': (42,.04,.02,6,6,1,4,0),
 'cheek_motion': (40,.05,.03,5,6,1,4,1),
 'lost_rise': (44,.03,.02,5,8,.85,3,2),
 'lost_rebound': (39,.04,.03,6,9,.9,3,3),
 'mixed': (37,.07,.06,6,7,1.1,4,4)
}

def pulse(name,seed):
    rng=np.random.default_rng(seed)
    period,resp,alt,*_=profiles[name]
    w,h,delay,b,s=rng.uniform([4.55,.15,12,3,-.1],[5.9,.56,18,6,.85])
    phi=rng.uniform(0,6.28)
    y=np.zeros(960)
    centers=[]
    i=rng.integers(-80,-25)
    while i<1040:
        phase=phi+i*.026
        c=i+rng.uniform(-.23,.23)
        centers.append(c)
        g=lambda m,v: np.exp(-.5*((T-c-m)/v)**2)
        amp=1+alt*(-1)**len(centers)+.035*np.cos(phase)
        y+=amp*(g(0,w*(1+.025*np.sin(phase)))+h*g(delay,b)+s*g(5,9))
        i+=round(period*(1+resp*np.sin(phase)+rng.normal(0,.012)))
    y+=.012*np.sin(.026*T+phi)
    y=(y-y.mean())/y.std()
    return y,np.diff(y,prepend=y[0]),gaussian_filter1d(y,2.6,radius=10,mode='nearest'),np.array(centers)

def acquire(name,seed):
    y,E,R,centers=pulse(name,seed)
    _,_,_,count,width,noise,size,mode=profiles[name]
    rng=np.random.default_rng(900000+seed)
    D=np.array([[-3,-2,0,2,3],[4,2,1,-1,-3],[-2,1,3,1,-2],
                [2,0,-2,0,2],[-4,3,-3,4,-3],[-5,-3,-1,3,5]],float)[mode]
    D=np.clip(D+rng.uniform(-.55,.55,5),-5,5)
    u=T[::2]
    face=np.interp(u+np.interp(u,np.linspace(0,958,5),D),T,R)
    gaps=rng.choice(centers[(centers>40)&(centers<915)],count,replace=False)
    gaps+= -4 if name=='lost_rise' else 10 if name=='lost_rebound' else rng.uniform(-8,15,count)
    record={}
    for tag,x,scale in [('e',E,.009),('r',face,.036)]:
        n=len(x)
        t=T if tag=='e' else u
        basis=np.column_stack((rng.uniform(.75,1.35,12)*rng.permutation([-1,1]*6),
                               np.ones(12),rng.permutation(np.linspace(-1,1,12))))
        sd=scale*noise*rng.uniform(.6,1.4,(n,12))
        motion=gaussian_filter1d(rng.normal(size=(n,2)),4,axis=0)*5
        motion[:,0]+=np.sin(.15*t)
        v=np.column_stack((x,motion))@basis.T+rng.normal(size=sd.shape)*sd
        extra=(tag=='e' and name=='wrist_motion') or (tag=='r' and name=='cheek_motion')
        for _ in range(30 if extra else 18):
            a=rng.integers(0,n-22)
            m=rng.integers(7,22)
            cols=rng.choice(12,size,replace=False)
            v[a:a+m,cols]+=np.hanning(m)[:,None]*basis[cols,0]*scale*rng.normal(0,32)
        valid=rng.random(v.shape)>.045
        for a in gaps:
            valid[abs(t-a-rng.uniform(-1,1))<width/2]=False
        for _ in range(5):
            a=rng.integers(n-10)
            valid[a:a+8]=False
        if tag=='e':
            v=np.rint(v*512)/512
        v[~valid]=0
        for k,z in zip(('value','basis','sd','valid'),(v,basis,sd,valid)):
            record[tag+'_'+k]=z
    return record,(y,E,R,D)
seeds={
'tachycardia' : [21078, 21116, 21122, 21236, 21301] ,
'slow' : [23490, 24543, 24593, 24642, 24950] ,
'alternans' : [27174, 27236, 27272, 27517, 27692] ,
'clock_reversal' : [29030, 29147, 29207, 29231, 29311] ,
'saturation_edge' : [31013, 32082, 32314, 32622, 32636] ,
'low_light' : [33359, 33777, 33784, 33836, 34011] ,
'wrist_motion' : [35014, 35091, 35369, 35673, 35726] ,
'cheek_motion' : [37171, 37222, 37236, 37283, 37844] ,
'lost_rise' : [39068, 39144, 39200, 39738, 39741] ,
'lost_rebound' : [41003, 41029, 41082, 41089, 41315] ,
'respiratory' : [25313, 25409, 25516, 25533, 25570] ,
'mixed' : [43016, 43060, 43169, 43190, 43358] ,
}
