"""Synthetic paired fan-beam acquisition. All generator state stays in the verifier."""
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter
from geometry import setup

# anatomy, grid, views, pitch, radius, spread, noise, drift, stripes, spikes, dropout, z change
SCANS = [
 ('chest',64,33,.86,155,.15,.055,.26,.18,.008,.04,.34),
 ('wrist',56,30,.79,98,.12,.052,.30,.20,.014,.07,.41),
 ('heart',64,32,.82,168,.18,.061,.28,.24,.012,.05,.37),
 ('abdomen',56,27,.90,180,.10,.050,.34,.16,.018,.04,.32),
 ('chest',56,28,.85,143,.19,.042,.31,.25,.015,.08,.46),
 ('heart',64,36,.78,151,.14,.070,.33,.22,.020,.08,.35),
 ('wrist',64,32,.85,110,.10,.060,.25,.17,.016,.04,.38),
 ('abdomen',64,31,.82,190,.17,.051,.29,.29,.016,.07,.48),
 ('chest',64,35,.78,180,.12,.070,.34,.21,.022,.09,.28),
 ('wrist',56,28,.86,108,.18,.055,.33,.24,.010,.06,.45),
 ('heart',56,29,.86,125,.11,.044,.28,.28,.019,.07,.46),
 ('abdomen',64,34,.81,145,.16,.065,.32,.20,.013,.10,.40)
]


def anatomy(rng,kind,n,change,spread):
    q = np.arange(n)-(n-1)/2
    x,y = np.meshgrid(q,q)
    def region(cx,cy,a,b,v,theta=0,delta=0):
        # Coordinates of reference slice on a 64 mm field
        params.append((cx,cy,a,b,v,theta,delta,rng.normal(size=4)))
    params=[]
    r = rng.uniform
    if kind=='wrist':
        region(0,0,24,19,.91,.23)
        for cx,cy,s in [(-10,-5,7),(6,-6,9),(15,6,5),(2,7,6),(-10,7,4)]:
            angle=r(-1,1)
            region(cx,cy,s,s*.79,r(1.6,2.05),angle)
            region(cx,cy,s-1.75,s*.79-1.55,1.13,angle)
            for _ in range(4):
                region(cx+r(-2,2),cy+r(-2,2),r(.4,1),r(1.1,2.6),r(1.25,1.6),r(0,3))
        region(-11,-6,6,.58,.95,-.6,-.06)
    else:
        region(0,0,26,21,.92)
        region(0,0,24,19,1.035)
        if kind!='abdomen':
            for sign in [-1,1]:
                region(sign*11,-1,8,13,r(.21,.34),-.22*sign)
                for i in range(6):
                    a=(i-2.6)*.45
                    region(sign*22*np.cos(a),17*np.sin(a),1.05,2.4,r(1.32,1.7),sign*a)
                for _ in range(5):
                    region(sign*r(8,14),r(-8,7),r(.55,1.3),r(1,2.3),r(.78,1.13),r(0,3))
            region(1,4,10,9,1.075,.48)
            region(-2,4,4,5,1.18,.2,.11)
            region(5,6,3,4,1.22,.3,-.09)
            for _ in range(6 if kind=='heart' else 2):
                a=r(0,6.28)
                region(1+8*np.cos(a),4+7*np.sin(a),r(.8,1.55),r(.8,1.6),r(1.45,2.05),a)
        else:
            region(-11,0,10,12,1.094,.45,.028)
            region(13,3,7,10,1.057,-.44)
            for sign in [-1,1]:
                region(sign*10,-8,4.8,6,1.147,.42*sign,-.045)
                region(sign*10,-8,2.1,3,1.02,.42*sign)
            for _ in range(9):
                region(r(-8,9),r(-4,11),r(1.2,3),r(1.1,2.6),r(.09,.6),r(0,3))
        region(0,-14,4.8,4,1.62)
        region(0,-14,3.4,2.5,1.14)
        region(-2,-8,1.9,2.4,1.36,0,.07)
    for _ in range(4):
        region(r(-14,14),r(-12,12),r(1,2.1),r(1,2.1),r(1.06,1.34),r(0,3),r(-.17,.19))
    angle=r(-.27,.27)
    xx=(x*np.cos(angle)+y*np.sin(angle))*64/n+r(-1,1)
    yy=(y*np.cos(angle)-x*np.sin(angle))*64/n+r(-1,1)
    stack=[]
    grain=gaussian_filter(rng.normal(size=x.shape),.75)*.016
    for k in range(2):
        im=np.zeros_like(x)
        for cx,cy,a,b,v,theta,delta,motion in params:
            dx,dy,da,db=change*k*motion
            X=xx-cx-dx
            Y=yy-cy-dy
            h=X*np.cos(theta)+Y*np.sin(theta)
            w=Y*np.cos(theta)-X*np.sin(theta)
            im[(h/max(.4,a+.35*da))**2+(w/max(.4,b+.35*db))**2<=1]=v+k*delta
        im+=(im>0)*(grain+rng.normal(0,.004,x.shape))
        for ax in (0,1):
            im=convolve1d(im,[spread,1-2*spread,spread],axis=ax)
        stack.append(im)
    return np.array(stack)


def mix(p,d):
    pads=np.pad(p,((0,0),(0,0),(1,1)))
    return .56*p+(.22-.5*d[...,None])*pads[...,:-2]+(.22+.5*d[...,None])*pads[...,2:]


def generate(i):
    rng=np.random.default_rng(4098311+i*137)
    kind,n,v,pitch,radius,spread,noise,drift,stripe,spike,drop,change=SCANS[i]
    b=int(np.ceil(1.12*n/pitch))|1
    shape=(2,v,b)
    a=(np.arange(v)+np.array([[0],[.5]])+rng.uniform(-.11,.11,(2,v)))*2*np.pi/v+rng.uniform(0,2*np.pi)
    if i%3==1:
        a+=.24*np.sin(a)
    data=setup(dict(n=n,angle=a,pitch=pitch,radius=radius,spread=spread,y=np.empty(shape)))
    x=anatomy(rng,kind,n,change,spread)*data['mask']
    p=np.stack([m@f.ravel() for m,f in zip(data['rays'],x)]).reshape(shape)
    d=np.clip(drift*(.63*np.sin(3*a)+rng.normal(0,.56,a.shape)),-.39,.39)
    enc=np.clip(d+rng.normal(0,.115,d.shape),-.40,.40)
    offset=rng.normal(0,stripe,b)
    offset[rng.choice(b,4,False)]*=3
    offset=offset.clip(-1.25,1.25)
    clean=mix(p,d)+offset
    sigma=noise*(1+.35*np.cos(a[...,None]*2))*np.exp((p-32)/55)
    dose=noise*(1+.35*np.cos(a[...,None]*2))
    bad=rng.random(shape)<spike
    y=clean+rng.normal(size=shape)*sigma+bad*rng.normal(0,2.,shape)
    valid=rng.random(shape)>drop
    for k in range(2):
        j=rng.integers(0,b-6)
        valid[k,v//4:v//2,j:j+5]=False
        if i%3==2:
            valid[k,v//2,:]=False
            d[k,v//2]=enc[k,v//2]
    # Regenerate the blind row as a locked readout.
    clean=mix(p,d)+offset
    data.update(y=np.where(valid,y,0.),valid=valid,sigma=dose*np.exp((np.where(valid,y,32.).clip(-4,75)-32)/55),encoder=enc)
    return data,(x,d,offset,clean)
