"""Private clamped curved membrane with intermittent rigid optics."""
import numpy as np
from scipy.spatial.transform import Rotation

# camera axis, prior noise (mm), breathing, contact scale, obscuration,
# disparity noise (px), gross error rate, dropout, pixel noise, rectification drift
CASES = [
 ('pan',0,1.5,1.,3,.24,.08,.28,.22,.20),
 ('axial',6,1.9,.9,4,.29,.08,.24,.24,.26),
 ('roll',.6,1.3,1.2,4,.26,.11,.28,.25,.16),
 ('mixed',0,2.4,1.,3,.27,.10,.32,.23,.32),
 ('pan',6,1.3,1.25,5,.28,.13,.20,.26,.30),
 ('roll',0,1.8,.9,3,.36,.07,.30,.23,.38),
 ('axial',.6,1.5,1.2,4,.23,.13,.35,.27,.16),
 ('mixed',6,2.,1.1,5,.29,.08,.30,.23,.22),
 ('pan',.6,1.9,.95,3,.24,.14,.37,.27,.25),
 ('axial',0,2.3,1.1,4,.31,.11,.30,.22,.32),
 ('roll',6,1.6,1.15,5,.3,.09,.27,.24,.30),
 ('mixed',.6,1.8,1.2,4,.32,.12,.30,.26,.26)
]


def project(p, T, K):
    q = (p-T[:3,3])@T[:3,:3]
    return q[:,:2]/q[:,2,None]*K[:2]+K[2:4], q[:,2]


def episode(case, seed):
    kind, noise, breath, force, tool, sd, errors, drop, jitter, drift = CASES[case]
    g = np.random.default_rng(seed)
    shape = (25,33)
    v,u = np.indices(shape).reshape(2,-1)/np.array([[12],[16]])-1
    n = u.size
    x,y = u*22, v*16.5
    z = g.uniform(61,69)+g.uniform(-4,4)*u+g.uniform(-3,3)*v+3*(u*u+v*v)
    z += 1.3*np.sin(3*u+g.uniform(-3,3))*np.cos(3*v)
    rest = np.c_[x,y,z]
    K = np.array([g.uniform(490,535),g.uniform(490,535),319.5,239.5,g.uniform(4.8,5.6)])
    rim = np.maximum(abs(u),abs(v))==1
    window = (1-u**2)*(1-v**2)
    phase, angle, phi = g.uniform(-np.pi,np.pi,3)
    axis = np.array([np.cos(angle),np.sin(angle)])
    center = g.uniform(-.37,.37,2)
    speed = np.r_[.84*axis,.25,.003,-.006,.004]
    if kind=='axial':
        speed = np.r_[.09*axis,1.14,.001,-.001,.001]
    if kind=='roll':
        speed = np.r_[.13*axis,.08,.001,.001,.027]
    if kind=='mixed':
        speed = np.r_[.68*axis,-.71,.011,-.008,.014]
    velocity = g.choice([-1,1])*speed
    travel = 0.
    plane = g.normal(size=3)
    width = g.uniform(.24,.34)
    offset = g.integers(0,3)
    pause = g.integers(7,10)
    restart = g.integers(12,15)
    def frames():
        nonlocal travel, plane
        for i in range(1,19):
            clock = i + offset
            if 4 <= clock <= pause or restart <= clock <= 17:
                rate = g.uniform(.65,1.15)
                if kind=="pan" and g.random()<.25:
                    rate = g.uniform(.21,.32)
                travel += (1 if clock<10 else -1)*rate
            T = np.eye(4)
            T[:3,3] = velocity[:3]*travel
            T[:3,:3] = Rotation.from_rotvec(velocity[3:]*travel).as_matrix()
            prior = None
            if noise and g.random()>.15:
                prior = T.copy()
                prior[:3,3] += g.normal(0,noise,3)
                prior[:3,:3] = T[:3,:3] @ Rotation.from_rotvec(g.normal(0,.0105,3)).as_matrix()
            a,b = center+.14*np.array([np.sin(.31*i+phi),np.cos(.43*i+phase)])
            du,dv = u-a,v-b
            load = force*min(i/3,1)*(.62+.38*np.sin(.56*i+phase))
            pressure = np.exp(-.5*((du/width)**2+(dv/(1.1*width))**2))*load
            resp = breath*(np.sin(.39*i+phi)-np.sin(phi))*.7
            twist = np.sin(.41*i+phase)*min(1,i/4)
            field = np.c_[.32*resp+pressure*(1.55*axis[0]+du)+.65*twist*v,
                          -.19*resp+pressure*(1.35*axis[1]+dv)-.75*twist*u,
                          resp*(1+.32*u)-2.95*pressure+.5*twist*np.sin(4*v+phi)]
            surface = rest+field*window[:,None]
            uv, depth = project(surface,T,K)
            # Moving instrument strip, specular loss and weak texture
            across = du*np.cos(phase)+dv*np.sin(phase)
            along = dv*np.cos(phase)-du*np.sin(phase)
            shaft = (abs(across)<tool/33)&(along>-.04)
            burst = .5*(1+np.sin(.85*i+phase))
            hidden = (g.random(n)<drop+.11*burst)|shaft
            hidden[rim] = g.random(rim.sum()) < .22+.10*burst
            quality = g.uniform(.45,1.,n)
            sigma = 1.42-.65*quality
            obs = uv + g.normal(size=(n,2))*(jitter*sigma)[:,None]
            plane = .74*plane+.67*g.normal(size=3)
            disp = K[0]*K[4]/depth + drift*(plane[0]+plane[1]*u+plane[2]*v)
            disp += sd*sigma*g.normal(size=n)
            bad = g.random(n)<errors*(.65+burst)
            bad |= (abs(across)<(tool+1.3)/33)&(along>.02)&~rim
            obs[bad] += g.normal(size=(bad.sum(),2))*4+axis*5
            quality[bad] *= g.uniform(.32,1.,bad.sum())
            badz = bad | (g.random(n)<.055)
            disp[badz] += g.normal(0,3.4,badz.sum())
            measured = K[0]*K[4]/np.clip(disp,16,90)
            measured[g.random(n)<.09+.14*burst] = 0
            tracks = np.c_[obs, measured, quality]
            tracks[hidden | (obs[:,0]<0) | (obs[:,0]>639) | (obs[:,1]<0) | (obs[:,1]>479)] = 0
            yield tracks, prior, T, surface, uv
    return rest, shape, K, frames()
