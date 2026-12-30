"""Material-coordinate B-mode phantom and frozen head emulation."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

# lateral, axial, roll, squeeze, bend, decorrelation, shadow, clutter,
# echo strength, asymmetry, decoder noise, view
REGIMES = {
    "roll":       (2,2,.105,.035,1,.31,.45,.12,.30,.05,.34,0),
    "slide":      (6,2,.03,.035,1,.28,.40,.10,.31,.06,.36,1),
    "pressure":   (2,3,.04,.13,2,.30,.46,.10,.29,.04,.33,0),
    "flex":       (2,2,.05,.06,5,.31,.50,.15,.32,.05,.37,1),
    "shadow":     (3,2,.04,.05,2,.29,.92,.12,.32,.04,.38,0),
    "reverb":     (3,2,.04,.05,2,.31,.52,.25,.33,.06,.36,1),
    "scatter":    (2,1,.05,.06,2,.58,.46,.10,.31,.04,.40,0),
    "faint":      (2,2,.05,.05,2,.35,.60,.13,.19,.05,.37,1),
    "lobulated":  (3,2,.05,.05,2,.30,.51,.14,.31,.12,.38,0),
    "rock":       (4,3,.09,.07,2,.33,.51,.15,.31,.05,.38,1),
    "attenuated": (3,2,.04,.05,3,.45,.81,.15,.25,.07,.41,0),
    "compound":   (4,2,.07,.09,3,.40,.72,.19,.28,.08,.41,1)
}
H,W = 80,96
Y,X = np.indices((H,W), dtype=float)
X -= (W-1)/2
Y -= (H-1)/2


def field(r, shape, sigma):
    f = gaussian_filter(r.standard_normal(shape), sigma)
    return (f-f.mean())/f.std()


def sweep(r, params, beta, rotation, n):
    dx,dy,roll,press,bend,dc,shadow,clutter,echo,lobe,noise,view = params
    a,b = (26,17) if view==0 else (20,22)
    a,b = np.array([a,b])*r.uniform(.91,1.09,2)
    cx,cy = r.uniform(-3,3,2)
    phase = r.uniform(0,2*np.pi,10)
    speeds = r.uniform(.55,1.25,5)
    reflect = [field(r,(136,152),(.66,1.05)) for _ in range(2)]
    grain = field(r,(136,152),5.)
    data, truth, motion = [], [], []
    for t in range(n):
        h = np.sin(phase[:5]+speeds*t)
        tx,ty,th,p,k = h * [dx,dy,roll,press,bend]
        c,s = np.cos(th), np.sin(th)
        u = (c*(X-tx)+s*(Y-ty))/(1+.4*p)
        v = (-s*(X-tx)+c*(Y-ty))/(1-p) - k*(u/40)**2
        if t:
            ox,oy,oc,os,op,ok = prev
            q = (v+ok*(u/40)**2)*(1-op)
            d = u*(1+.4*op)
            motion.append([X-(oc*d-os*q+ox),Y-(os*d+oc*q+oy)])
        prev = tx,ty,c,s,p,k
        angle = np.arctan2((v-cy)/b,(u-cx)/a)
        radial = np.hypot((u-cx)/a,(v-cy)/b)
        shape = 1+lobe*np.cos(3*angle+phase[5])+.032*np.cos(5*angle+phase[6])
        z = (shape-radial)*np.sqrt(a*b)
        truth.append(z)

        # Spatially correlated complex echoes plus a fresh out-of-plane component.
        def sample(f):
            return map_coordinates(f,[v+68,u+76],order=1,mode='reflect')
        iq = [np.sqrt(1-dc**2)*sample(f)+dc*field(r,X.shape,(.66,1.05)) for f in reflect]
        env = np.log1p(2.3*np.hypot(*iq))
        amp = .31-.035*np.tanh(z/1.8)+.025*sample(grain)
        amp += echo*np.exp(-.5*(z/.85)**2)*(.87+.22*np.cos(4*angle+phase[7]))
        amp += clutter*np.exp(-.5*((z+4.4+.9*np.sin(3*angle+t*.4))/1.1)**2)
        gain = 1+.12*np.sin(t+phase[8])-.002*Y
        beam = X-11*np.sin(t*.63+phase[9])-.19*Y
        gain *= 1-shadow*np.exp(-.5*(beam/7)**2)/(1+np.exp(-(Y+14)/4))
        img = np.clip(gain*amp*env+r.normal(0,.018,X.shape),0,1)
        # Decoder maps include persistent spatial offsets and transient modes.
        modes = [np.ones_like(X), v/18, u/21, (u*u-v*v)/440]
        transient = [field(r,(9,11),.85) for _ in range(8)]
        modes += [cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC)
                  for f in transient]
        f = np.stack(modes).reshape(12,-1)
        f += .035*r.standard_normal(f.shape)
        drift = (beta @ f).reshape(X.shape)
        feat = (rotation @ f).reshape(12,H,W)
        residual = noise*field(r,X.shape,2.)
        teacher = z+drift+residual
        restored = z+drift+.35*residual+1.05*field(r,X.shape,4.)
        data.append((img,teacher,restored,feat))
    im,L,R,F = [np.array(g,dtype=np.float32) for g in zip(*data)]
    return (im,L,R,F),np.array(truth,np.float32),np.array(motion,np.float32)


def case(seed,idx,j):
    r = np.random.default_rng([seed,idx,j])
    params = list(REGIMES.values())[idx]
    rotation = np.linalg.qr(r.normal(size=(12,12)))[0]
    beta = r.normal(size=12)
    beta[:4] *= 2.4/np.linalg.norm(beta[:4])
    beta[4:] *= 2.2/np.linalg.norm(beta[4:])
    return sweep(r,params,beta,rotation,10),sweep(r,params,beta,rotation,8)
