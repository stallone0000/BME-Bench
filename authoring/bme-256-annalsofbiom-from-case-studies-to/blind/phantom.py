"""Analytic divergence-free helical transport plus stream-function modes."""
import numpy as np
from scipy.ndimage import gaussian_filter

# axial scale, core width, eccentricity, twist, secondary, reverse, transverse PSF,
# noise, dropout, drift, low axial VENC, timing width
CASES = [
 (1120,.49,.31, .30, 85,110,.68,.031,.45, 65,450,.105),
 (1740,.30,.49,-.52,125,120,.79,.037,.92, 75,410,.085),
 (1460,.38,.57, .65,175, 95,.67,.044,.76, 98,490,.090),
 (1350,.43,.23,-.35,105,265,.85,.032,.75,100,390,.110),
 (1810,.32,.38, .34,100,145,.76,.038,1.0,120,380,.068),
 (1240,.52,.36,-.64,175,205,.71,.043,.60,130,450,.100),
 (1590,.36,.45, .46,130,145,.86,.045,.96,100,430,.098),
 (1290,.41,.34,-.40,155,180,.77,.041,.86,170,360,.073),
 (1490,.34,.56, .38,145,235,.84,.036,.88,112,415,.106),
 (1690,.39,.28,-.56,105,190,.69,.048,.96,125,370,.087),
 (1170,.47,.47, .55,180,170,.81,.039,.98,135,390,.082),
 (1650,.33,.51,-.45,145,215,.82,.042,.99,150,405,.078),
]


def generate(case, seed):
    amp,w,e,k,s,rev,blur,noise,loss,drift,low,width = CASES[case]
    rng = np.random.default_rng(seed)
    U = rng.uniform
    n, nz, nt = 22, 9, 20
    dx = U(1.63,1.96)
    radius = U(6.55,7.45)*dx
    spacing = np.array([dx,dx,3.75])
    sigma = np.array([blur,blur,U(.47,.74)])
    dt = U(.034,.051)
    X = (np.arange(n)-(n-1)/2)*dx/radius
    x,y,z,t = np.ix_(X,X,np.linspace(-1,1,nz),np.arange(nt)/nt)
    r2 = x*x+y*y
    wall = (1-r2).clip(0)
    peak = U(.18,.31)
    def wave(delay,spread):
        return np.exp(-.5*(((t-peak-delay+.5)%1-.5)/spread)**2)
    pulse = wave(0,width)
    tail = wave(.16,.077)
    back = wave(.29,.069)
    phase = 2*np.pi*(t-peak)
    theta = U(-np.pi,np.pi)+k*z+.34*np.sin(phase)
    a = x*np.cos(theta)+y*np.sin(theta)
    b = y*np.cos(theta)-x*np.sin(theta)
    core = np.exp(-.5*(((a-e)/w)**2+(b/(w*U(.75,1.18)))**2))
    shelf = np.exp(-.5*(((a+.54)/.32)**2+((b-.13)/.43)**2))
    base = (amp*(.46*pulse+.18*tail)+42+18*np.cos(phase)-.57*rev*back)
    skew = amp*.72*(pulse+.23*tail)*core-rev*(.5*tail+back)*shelf
    axial = wall*(base*(1+.44*r2)+skew)
    # theta(z) rotates the axial perturbation. Associated azimuthal transport
    # cancels its axial derivative. The axisymmetric part needs no compensation.
    swirl = k*radius/15*wall*skew + s*wall*(1.75*pulse-1.1*tail+.39*np.sin(phase+.47*z))
    u,v = -y*swirl,x*swirl
    # psi = coefficient * R * wall**2 * Gaussian in normalized coordinates
    for sign in (-1,1):
        l = U(.31,.51)
        cx = .32*np.cos(theta)+sign*.24*np.sin(theta)
        cy = .32*np.sin(theta)-sign*.24*np.cos(theta)
        g = np.exp(-.5*((x-cx)**2+(y-cy)**2)/l**2)
        scale = s*sign*(.77*wave(.05*sign,.14)+.28*np.sin(phase*2+sign+z))*g*wall
        u -= scale*(4*y+wall*(y-cy)/l**2)
        v += scale*(4*x+wall*(x-cx)/l**2)
    truth = np.stack([u,v,axial],-1)
    venc = np.array([[290,310,low],[850,900,2250]],float)
    blurred = gaussian_filter(truth, (*sigma,0,0),mode='nearest',truncate=4)
    raws,mags = [],[]
    for j,V in enumerate(venc):
        # Dynamic spatial bias plus coherent motion outside the target lumen.
        offset = np.zeros_like(truth)
        for f in (1,x,y,z,x*y,y*z,z*x,x*x,y*y,z*z,x*y*z,x**3,y**3):
            scale = .25 if np.ndim(f)==0 else .105
            offset += f[...,None]*drift*scale*(rng.normal(size=3)+
                       np.sin(phase[...,None]+U(-3,3,3))*U(.2,.85,3)) if np.ndim(f) else drift*scale*rng.normal(size=3)
        angle = U(-3,3)
        ghost = np.exp(-((x-1.34*np.cos(angle))**2+(y-1.34*np.sin(angle))**2)/.065)
        offset += (ghost*(r2>1.23)*(pulse-.23*back))[...,None]*U(-360,360,3)
        # Intravoxel loss and transient signal voids.
        m = (.62+.37*(r2<1))*(1+.09*x-.06*y+.05*z)
        m = m*(1-.24*pulse*core)
        for _ in range(3):
            dist = ((x-U(-.55,.55))**2+(y-U(-.55,.55))**2)/U(.045,.21)
            hole = np.exp(-dist-((z-U(-1,1))/.68)**2)*wave(U(-.14,.24),.083)
            m *= 1-loss*hole
        mag = np.clip(m+rng.normal(0,.035,m.shape),.04,1.4)
        measured = blurred + offset + rng.normal(size=truth.shape)*V*noise/mag[...,None]
        bad = rng.random(m.shape) < .005+(.14*(mag<.32))
        measured[bad] = U(-1,1,measured[bad].shape)*V
        wrapped = (measured+V)%(2*V)-V
        raw = wrapped[..., [2,0,1]]
        raw[...,2] *= -1
        raws.append(np.swapaxes(raw[:,::-1],0,1))
        mags.append(np.swapaxes(mag[:,::-1],0,1))
    return dict(raw=np.stack(raws), magnitude=np.stack(mags), venc=venc,
                spacing=spacing, dt=dt, radius=radius, sigma=sigma),truth
