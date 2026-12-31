"""Material-coordinate ventricular wall and complex speckle acquisition."""
import numpy as np
import cv2

# shortening, narrowing, delay, local loss, drift, phase turnover, shadow, noise, width, lateral blur
REGIMES = [
    (.22,.16,.04,.08,2,.85,.20,5,32,1.25),
    (.26,.20,.05,.15,3,1.18,.38,6,30,1.5),
    (.16,.11,.14,.65,3,.92,.28,6,36,1.25),
    (.21,.15,.08,.22,5,1.15,.45,6,34,1.4),
    (.19,.17,.12,.45,2,1.48,.35,7,32,1.5),
    (.18,.14,.06,.18,3,1.00,.76,6,28,1.6),
    (.24,.19,.08,.19,2,1.20,.42,9,28,1.15),
    (.17,.12,.14,.35,4,1.25,.5,6,39,1.65),
    (.23,.18,.04,.07,4,.96,.57,7,35,1.7),
    (.20,.13,.13,.58,3,1.22,.52,6,33,1.2),
    (.21,.17,.10,.26,5,.90,.44,8,29,1.5),
    (.15,.10,.08,.30,4,1.50,.65,7,38,1.35),
]


def cine(k, seed, block=None):
    rng = np.random.default_rng(seed)
    uni = rng.uniform
    sy,sx,lag,loss,drift,turn,shade,noise,r,bw = REGIMES[k]
    r += uni(-1,1)
    T, n = 24 + 2*(k%3), 31
    q = int(rng.integers(0,T))
    if block is not None:
        q = [0, T//4, T//2, 3*T//4][block] + (int(rng.integers(-1,2)) if block else 0)
    noise += .7
    shade = min(.85,shade+.05)
    wall = uni(6.2,8.4)
    side = int(rng.choice([-1,1]))
    peak = uni(.35,.46)
    theta = uni(-.12,.12)
    roll = uni(-.05,.05)
    focus = uni(32,65)
    phase = uni(-np.pi,np.pi)
    # U-shaped wall, arc-length samples, apex toward transducer
    h = 56.
    s = np.linspace(-np.pi*r/2-h, np.pi*r/2+h, n)
    a = np.clip(s/r, -np.pi/2, np.pi/2)
    px = r*np.sin(a)
    py = 15+r*(1-np.cos(a))+np.maximum(abs(s)-np.pi*r/2,0)
    def motion(x,y,u):
        delay = lag*(.5+.5*np.tanh(side*x/19))
        f = np.clip((u-delay)/(peak+.02),0,1)
        g = np.clip((u-peak-.02-delay)/(.46-delay*.6),0,1)
        pulse = np.sin(np.pi*.5*f)**2*np.cos(np.pi*.5*g)**2
        regional = np.exp(-((x-side*r)/26)**2-((y-focus)/27)**2)
        c = pulse*(1-loss*regional)
        dx = -sx*r*np.tanh(x/(.61*r))*c + .11*c*(x-r*np.tanh(x/(.58*r)))
        dy = -sy*(y-15)*c + .8*pulse
        return dx,dy
    yy,xx = np.indices((128,128),dtype=np.float32)
    def field():
        a = cv2.GaussianBlur(rng.standard_normal(xx.shape,dtype=np.float32),(0,0),bw,sigmaY=.80)
        return a/a.std()
    def pair():
        return np.stack([field(),field()],axis=-1)
    A,B,C = pair(),pair(),pair()
    static = np.linalg.norm(pair(),axis=-1)
    images,truth = [],[]
    # Short acoustic coupling losses during ejection and filling.
    flashes = [round(.17*(T-1)), round(.65*(T-1))]
    if k%3==0:
        flashes = flashes[:1]
    if k%3==2:
        flashes.append(round(.85*(T-1)))
    for frame,u in enumerate(np.linspace(0,1,T)):
        angle = theta+roll*np.sin(2*np.pi*u)
        co,si = np.cos(angle),np.sin(angle)
        tx = 64 + drift*np.sin(2*np.pi*u+phase)+1.5*u
        ty = 61 + drift*.65*np.cos(2*np.pi*u+phase)-u
        dx,dy = motion(px,py,u)
        X,Y = px+dx,py+dy-61
        truth.append(np.stack([co*X-si*Y+tx,si*X+co*Y+ty],1))
        X = np.float32(co*(xx-tx)+si*(yy-ty))
        Y = np.float32(-si*(xx-tx)+co*(yy-ty)+61)
        x,y = X,Y
        for _ in range(7):
            dx,dy = motion(x,y,float(u))
            x,y = X-dx,Y-dy
        d = np.hypot(x,np.minimum(y-15-r,0))-r
        env = (.11+.90/(1+np.exp(np.clip((abs(d)-wall)/1.35,-30,30)))
               + .36*np.exp(-((d+wall)/1.25)**2)+.15*(d>wall))
        def pull(a):
            return cv2.remap(a,np.float32(x+64),np.float32(y),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        p = turn*np.sin(np.pi*u)**2
        b = .45*np.sin(2*np.pi*u)
        speckle = pull(A)*np.cos(p)*np.cos(b)+pull(B)*np.sin(p)*np.cos(b)+pull(C)*np.sin(b)
        echo = np.linalg.norm(speckle,axis=-1)
        shadow = np.exp(-((xx-64-side*(r*.8+6*np.sin(6*u+phase)))/10)**2)
        gain = (1-shade*shadow*(.65+.35*np.sin(8*u+phase)))*(.92+.13*np.sin(7*u))
        amp = gain*env*echo + (.033+.09*shadow)*static + .035
        if frame in flashes:
            fraction = uni(.005,.075)
            amp = fraction*amp+(.5+.2*shadow)*static+.14
        z = 78*np.log1p(3.9*amp) + noise*rng.standard_normal(xx.shape)
        images.append(np.clip(z,0,255).astype(np.uint8))
    return np.array(images),np.array(truth),q
