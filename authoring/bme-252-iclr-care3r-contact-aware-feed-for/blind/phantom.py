import numpy as np

# tilt, bend, stereo noise, dropout, stain, range noise, gauge drift,
# corruption, blade drift, speed, outage
MODES = [
 (.62,.28,.18,.17,.18,.095,.07,.10,.86,1.0,4),
 (.88,.39,.16,.20,.14,.088,.06,.08,.70,1.1,3),
 (.48,.55,.17,.22,.18,.092,.05,.07,.96,.9,4),
 (.54,.31,.24,.34,.19,.082,.05,.09,.80,1.1,3),
 (.63,.24,.16,.19,.29,.09,.05,.09,.88,.9,4),
 (.58,.33,.17,.22,.14,.125,.06,.13,.70,1.,3),
 (.62,.38,.18,.17,.18,.09,.12,.08,.90,1.,3),
 (.55,.32,.16,.20,.14,.084,.06,.19,.75,.9,3),
 (.67,.29,.19,.19,.21,.09,.07,.08,1.38,1.,4),
 (.58,.34,.18,.21,.15,.088,.07,.09,.84,1.5,3),
 (.64,.28,.17,.20,.17,.09,.06,.09,.80,1.,8),
 (.72,.42,.20,.28,.22,.10,.09,.11,1.1,1.2,5),
]
N = 64
STATIONS = np.array([0.,.08,.2,.4,.7,1.])


def surface(b, x, y):
    a,l,m,p,q,r = b.T[:,:,None]
    return a + l*x + m*y + p*x*x + q*x*y + r*y*y


def plane(c, b):
    # Independent batched evaluation of the masked two-ring operator.
    theta = np.arange(16)*np.pi/8
    off = np.vstack([r*np.stack((np.cos(theta),np.sin(theta)),1) for r in (6,16)])
    xy = c['tip'][:,None,:]+off
    base = np.floor(xy).astype(int)
    frac = xy-base
    z = np.zeros(xy.shape[:2])
    occ = z.copy()
    for i in range(4):
        shift = np.array([i%2,i//2])
        uv = base+shift
        w = np.prod(1-abs(frac-shift),axis=2)
        occ += w*(c['mask'][np.arange(len(b))[:,None],uv[:,:,1],uv[:,:,0]] != 0)
        z += w*surface(b,*np.moveaxis((uv-c['tip'][:,None,:])/16,2,0))
    valid = (occ<.001) & (z>0)
    assert np.all(valid.sum(1)>=6)
    pts = np.dstack(((xy-[47.5,39.5])/170*z[:,:,None],z))
    center = (pts*valid[:,:,None]).sum(1)/valid.sum(1)[:,None]
    d = (pts-center[:,None,:])*valid[:,:,None]
    normal = np.linalg.eigh(d.transpose(0,2,1)@d)[1][:,:,0]
    normal *= np.where(normal[:,2:] > 0,-1.,1.)
    proj = -np.sum(normal*np.column_stack(((c['tip']-[47.5,39.5])/170,np.ones(len(b)))),1)
    intercept = -np.sum(center*normal,1)/proj
    return intercept, normal, proj


def scene(seed, mode):
    rng = np.random.default_rng(seed)
    U, G = rng.uniform, rng.standard_normal
    tilt,bend,noise,drop,stain,err,drift,bad,bias,speed,black = MODES[mode]
    t = np.arange(N)
    def wave(period):
        return np.sin(2*np.pi*t/U(.85*period,1.15*period)+U(0,6.28))
    tip = np.column_stack((50+4*wave(45),40+4*wave(36)))
    phi = U(-.55,.55)+.15*wave(42)
    axis = -np.stack([np.cos(phi),np.sin(phi)],1)
    length = U(29,34)+1.5*wave(37)
    shaft = tip+axis*length[:,None]
    y,x = np.indices((80,96))
    X = x.ravel()-tip[:,:1]
    Y = y.ravel()-tip[:,1:]
    ax,ay = axis.T[:,:,None]
    along = (X*ax+Y*ay)/length[:,None]
    blade = (along>=0)&(along<=1)&(abs(X*ay-Y*ax)<(2.4+1.45*np.tanh(5*along)))
    mask = np.zeros_like(X,np.uint8)
    mask[(Y+0.28*X>11+3*wave(29)[:,None]) & (X>6)] = 2
    mask[(X+Y< -25+3*wave(21)[:,None])] = 10
    mask[blade] = 1
    c = dict(tip=tip,shaft=shaft,mask=mask.reshape(N,80,96))
    z0 = U(32,40)+1.6*wave(38)+.3*wave(14)
    angle = np.pi+phi+U(-1.70,1.70)+.37*wave(46)
    mag = tilt*(.80+.18*wave(54))*16*z0/170
    b = np.column_stack((z0, mag*np.cos(angle),mag*np.sin(angle),
                         *[bend*(U(-.65,.65)+.45*wave(40)) for _ in range(3)]))
    intercept, normal, proj = plane(c,b)
    gap = np.maximum(0., U(.75,1.15)+1.73*wave(26/speed)+.38*wave(12/speed))
    ztip = intercept-gap/proj
    slope = U(-6.7,-5.6)+.74*wave(38)+.22*wave(15)
    curl = U(-.95,.48)+.24*wave(52)
    bow = U(-.68,.68)+.25*wave(36)
    width = U(.095,.145)
    def profile(s):
        return (ztip[:,None]+slope[:,None]*s+curl[:,None]*(1-np.exp(-s/width))
                +bow[:,None]*s*s)
    actual = profile(STATIONS)
    # Smooth stereo mismatch and spatially contiguous matching failures.
    stereo = b.copy()
    stereo[:,0] += .047*G(N)+.047*wave(28)
    stereo[:,1:3] += .047*G((N,2))+.029*np.stack([wave(22),wave(18)],1)
    measured = surface(stereo,X/16,Y/16)+noise*G(X.shape)
    for _ in range(3):
        patch = (X-U(-17,17)+5*wave(26)[:,None])**2+(Y-U(-17,17)+4*wave(33)[:,None])**2
        measured += (patch<stain*130)*U(.8,2.3)*rng.choice([-1,1])
    shift = bias*(U(-.9,.9)+.6*wave(42)+.22*wave(21))+.075*G(N)
    inst = profile(np.clip(along,0,1))+shift[:,None]+noise*1.24*G(X.shape)
    inst += .056*G(N)[:,None]*along
    measured[blade] = inst[blade]
    faults = rng.random(X.shape)<.063
    measured[faults] += G(faults.sum())*1.8
    measured[(mask>1)|(rng.random(X.shape)<drop+.13*blade)] = 0.
    measured[blade & (along<.14) & (wave(18)[:,None]>.46)] = 0.
    c['depth'] = measured.clip(0,80).astype('f4').reshape(N,80,96)
    # Cross-view ranges refer to clean tissue at fractional landmark coordinates.
    a = np.arange(8)*2*np.pi/8+U(0,1)+.12*wave(35)[:,None]
    rad = U(8,19,(1,8))+wave(25)[:,None]
    u,v = rad*np.cos(a),rad*np.sin(a)
    c['anchors'] = tip[:,None,:]+np.stack([u,v],2)
    z = surface(b,u/16,v/16)
    xyz = np.dstack(((c['anchors']-[47.5,39.5])/170*z[:,:,None],z))
    tip3 = np.column_stack(((tip-[47.5,39.5])/170*ztip[:,None],ztip))
    d = np.linalg.norm(xyz-tip3[:,None,:],axis=2)
    scale = 1+drift*(U(-.4,.4)+.7*wave(32))+.008*G(N)
    c['gauge'] = 9.2*scale+.125*G(N)
    d = d*scale[:,None]+err*G(d.shape)
    d += (rng.random(d.shape)<bad)*G(d.shape)*1.26
    d[rng.random(d.shape)<.16] = 0.
    for lo in (rng.integers(4,21),rng.integers(34,50)):
        d[lo:lo+black]=0
        c['gauge'][lo:lo+black]=0
    c['ranges'] = d.clip(0,20)
    return c,(gap,normal,actual)
