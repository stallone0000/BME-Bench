import numpy as np
from scipy.ndimage import gaussian_filter
from scene.gaussian_model import GaussianModel
from gaussian_renderer import project, opacity_at

# angular sweep, noise, nuisance field, motion, pulse duration, width spread,
# temporal samples, crossing density, subtraction streaks, timing dispersion
SETTINGS = [
 (198,.030,.012,.6,.16,.18,20,1.,1,.12),
 (138,.036,.018,.8,.14,.22,18,1.,2,.12),
 (185,.048,.014,.7,.17,.21,20,.9,2,.10),
 (168,.032,.024,.8,.15,.22,19,1.,2,.12),
 (195,.033,.015,1.3,.16,.20,18,1.,2,.13),
 (182,.030,.012,.7,.11,.18,19,.9,1,.11),
 (157,.036,.016,.7,.17,.32,18,1.,2,.14),
 (192,.031,.012,.8,.15,.20,15,1.,2,.12),
 (172,.034,.014,.7,.16,.20,19,.60,1,.10),
 (189,.033,.017,.7,.16,.20,19,1.,6,.12),
 (183,.031,.015,.9,.15,.18,20,.85,2,.19),
 (145,.041,.020,1.,.13,.26,17,.8,3,.15)]
B,L,K,H = 14,12,10,60


def camera(a, pitch):
    x,y = np.cos(a),np.sin(a)
    c,s = np.cos(pitch),np.sin(pitch)
    return np.array([[x,-y,0,0],[s*y,s*x,-c,0],[c*y,c*x,s,150],[150,0,0,0]])


def render(scan, truth, cams, times, shift):
    model = GaussianModel(scan)
    model._time_opacity, width, _ = truth
    uv, a, b = project(model, cams, H)
    uv += shift
    cov = a + b * np.repeat(width,L)[None,:,None,None]**2
    # Equal source intensity. Transmission products commute.
    inv = np.linalg.inv(cov)
    import ctypes as ct
    if not hasattr(render,'fn'):
        import subprocess,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            so = tmp+'/raster.so'
            cmd = ['g++','-O3','-ffp-contract=off','-fPIC','-shared',
                   str(Path(__file__).with_name('raster.cpp')),'-o',so]
            subprocess.run(cmd,check=True)
            render.fn = ct.CDLL(so).raster
            render.fn.restype = None
    alpha = np.stack([opacity_at(model,t) for t in times])
    out = np.ones((len(times),H,H))
    arrays = [np.ascontiguousarray(z) for z in (uv,cov,inv,alpha,out)]
    render.fn(len(times),B*L,H,*(ct.c_void_p(z.ctypes.data) for z in arrays))
    return 1-out


def make(regime, seed):
    sweep, sigma, field, motion, duration, spread, F, fan, streak, delay = SETTINGS[regime]
    rng = np.random.default_rng(seed)
    U,N = rng.uniform,rng.normal
    clock = np.linspace(0,1,F)
    clock[1:-1] += U(-.33,.33,F-2)/(F-1)
    az = np.deg2rad(sweep)*(clock-.5)+U(-.3,.3)
    cams = np.stack([camera(a,.08*np.sin(2*a)) for a in az])
    knots = np.linspace(0,1,K)
    x = np.linspace(0,1,L)
    tracks, radii, curves = [],[],[]
    # Trunks and daughter segments, in physical coordinates
    for j in range(B):
        if j<4:
            phi = (j+.5)*np.pi/2 + N(0,.16)
            start = np.array([10*fan*np.cos(phi),10*fan*np.sin(phi),-16.])
            vec = np.r_[-.48*start[:2],17.]
            radius = U(.84,1.12)
            peak = U(.25,.37)
        else:
            parent = (j-4)%4 if j<12 else j-8
            start = tracks[parent][-1]
            phi = np.arctan2(start[1],start[0])+(.86 if j<8 else -.86)+N(0,.25)
            vec = np.array([12*np.cos(phi),12*np.sin(phi),U(8,14) if j<12 else U(-9,0)])
            radius = U(.39,.70)
            peak = U(.40,.64) if j<12 else U(.56,.72)
        bend = N(size=(2,3))*np.array([[1.8],[.62]])
        tracks.append(start+x[:,None]*vec+np.sin(np.pi*x[:,None]*[1,2])@bend)
        radii.append(radius)
        # Dispersive passage and late recirculation with possible focal attenuation.
        loc = peak + x*U(.5,1.35)*delay
        width = duration*U(.83,1.18)*(1+.14*x)
        strength = U(.33,.53) if j<4 else U(.18,.42)
        amp = strength*(1+U(-.16,.16)*np.sin(5*x+U(0,6)))
        if U()<.35:
            amp *= 1-U(.25,.56)*np.exp(-((x-U(.2,.8))/.14)**2)
        d = (knots[None]-loc[:,None])/width[:,None]
        curves.append(amp[:,None]*(np.exp(-.5*(d/np.where(d>0,1.16,.87))**2)
                       +U(.06,.20)*np.exp(-.28*(d-2.7)**2)))
    xyz = np.stack(tracks)
    tangent = np.gradient(xyz,axis=1).reshape(-1,3)
    length = np.linalg.norm(tangent,axis=1)
    tx,ty,tz = (tangent/length[:,None]).T
    radius = np.repeat(radii,L)
    scan = dict(camera=cams, time=clock, knots=knots, xyz=xyz.reshape(-1,3),
                rotation=np.stack([1+tx,0*tx,-tz,ty],axis=1),
                scale=np.stack([np.clip(.54*length,.64,1.28),radius,radius],axis=1),
                base=np.full(B*L,.018), branch=np.repeat(np.arange(B),L))
    width = 1+U(-spread,spread,B)
    shift = motion*(.59*np.sin(clock[:,None]*U(5,12,2)+U(0,6,2))+N(0,.31,(F,2)))
    shift[F//2:F//2+2] += motion*U(-.8,.8,2)
    shift = np.clip(shift,-2,2)
    truth = np.vstack(curves), width, shift
    image = render(scan,truth,cams,clock,shift[:,None])
    bias = gaussian_filter(N(size=image.shape),(0,4,4))
    image += field*bias/bias.std()
    y,x = np.mgrid[:H,:H]
    for v in image:
        for _ in range(streak):
            angle = U(-np.pi,np.pi)
            d = np.cos(angle)*(x-30)+np.sin(angle)*(y-30)-U(-21,21)
            v += U(-.13,.13)*np.exp(-d*d/U(.35,2.5))
    image += N(size=image.shape)*sigma*U(.75,1.25,(F,1,1))
    scan['image'] = image
    return scan,truth


def scores(scan, truth, fit):
    times = (np.arange(14)+.5)/14
    views = np.stack([camera(2.3-4.6*t,.24*np.cos(7*t)) for t in times])
    target, pred = (render(scan,s,views,times,0.) for s in (truth,fit))
    def rel(y,x):
        return np.sqrt(np.sum((y-x)**2)/np.sum(y*y))
    p,w,d = truth
    q,v,h = fit
    thin = scan['scale'][:,1]<.75
    return np.array([rel(target,pred), rel(p[thin],q[thin]),
                     rel(np.diff(p),np.diff(q)), np.sqrt(np.mean((w-v)**2)),
                     np.sqrt(np.mean(np.sum((d-h)**2,axis=1))),
                     np.sqrt(np.mean(np.maximum((q-p)[p<.02],0.)**2))])
