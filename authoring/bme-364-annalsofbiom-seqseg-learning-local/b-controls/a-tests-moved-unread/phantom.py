"""Fully labelled arterial trees with partial-volume and contrast degradation."""
import numpy as np
from scipy import ndimage as nd

# slice spacing, PSF scale, RMS noise, stenosis, ectasia, bolus dip,
# tortuosity, branch calibre, late venous contamination
profiles = [
 (1., .86,.105, .12,.06,.15,1.4,1.,.55),
 (1.32,.92,.090,.22,.10,.22,1.2,1.,.6),
 (1.1,.97,.128,.10,.14,.20,1.7,1.,.55),
 (.95,.88,.097,.49,.06,.17,1.3,1.,.7),
 (1.12,.94,.105,.17,.42,.21,1.6,1.,.8),
 (1.02,.91,.098,.26,.12,.43,1.3,1.,.68),
 (.93,.93,.10,.12,.12,.21,2.8,1.,.58),
 (1.10,.87,.094,.22,.1,.15,1.6,.80,.62),
 (1.18,.93,.114,.30,.1,.22,1.6,1.,1.),
 (1.22,1.02,.096,.14,.16,.22,1.3,.9,.65),
 (1.,.95,.118,.33,.22,.29,2.1,.92,.8),
 (1.27,.95,.111,.31,.26,.30,1.8,.87,.92)
]


def make(regime, seed):
    dz, b, noise, sten, ect, dip, bend, scale, contam = profiles[regime]
    rng = np.random.default_rng(seed)
    U = rng.uniform
    shape = (82,80,80)
    spacing = np.array([.8,.8,.8*dz])
    root = np.array([rng.integers(36,45),rng.integers(36,45),7])
    rot = U(0, 2*np.pi)
    main = np.zeros(shape,bool)
    small = main.copy()
    vein = main.copy()
    lines = []
    grid = np.ogrid[:82,:80,:80]
    X,Y,Z = [v.astype('f') for v in grid[::-1]]

    def paint(mask, xyz, radius):
        for p,r in zip(xyz,radius):
            lo = np.maximum(0, np.ceil(p-r/spacing).astype(int))
            hi = np.minimum(shape[::-1], np.floor(p+r/spacing).astype(int)+1)
            if np.any(lo >= hi):
                continue
            sl = tuple(map(slice,lo[::-1],hi[::-1]))
            d = [(np.arange(i,j)-c)*s for i,j,c,s in zip(lo,hi,p,spacing)]
            mask[sl] |= (d[2][:,None,None]**2+d[1][None,:,None]**2+d[0]**2 <= r*r)

    def ray(angle):
        return np.array([np.cos(angle),np.sin(angle),0])
    z = np.linspace(4,55,165)
    phi = U(0,6)
    trunk = (root + (z[:,None]-7)*[0,0,1] +
             bend*np.sin((z[:,None]-7)/10)*ray(rot+phi)*2 +
             bend*np.sin((z[:,None]-7)/5)*ray(rot+1))
    R = U(4.2,4.8)
    gauss = lambda x,w: np.exp(-.5*(x/w)**2)
    r = R*(1-.19*z/55-sten*gauss(z-U(21,34),3.4)+ect*gauss(z-43,5))
    paint(main,trunk,r)
    lines.append(trunk[::4])
    # Paired iliacs, renal and additional side vessels. Vary takeoff,
    # curvature, termination, calibre and secondary branch direction.
    t = np.linspace(0,1,119)[:,None]
    for j,base in enumerate([55,55,34,32,18,44]):
        q = trunk[np.argmin(abs(z-base-U(-2,2)))] if j>=2 else trunk[-1]
        a = rot + [0,np.pi,.47,3.55,1.85,4.95][j]+U(-.32,.32)
        length = U(14,21) if j<2 else U(21,29)
        rise = U(18,22) if j<2 else U(-7,12)
        path = (q + t*(length*ray(a)+[0,0,rise]) +
                np.sin(np.pi*t)*bend*U(-2,2)*ray(a+1.5) +
                np.sin(2*np.pi*t)*[0,0,bend*.8])
        rr = (U(2.55,3.1) if j<2 else scale*U(1.65,2.15))*(1-.24*t[:,0])
        paint(main if j<2 else small,path,rr)
        lines.append(path[::4])
        if j in (0,2,3,4):
            path2 = path[62] + t*(ray(a+U(.75,1.6))*U(8,13)+[0,0,U(6,14)])
            paint(small,path2,scale*(1.55-.34*t[:,0]))
            lines.append(path2[::4])
    truth = main | small
    for ang in (rot+1.2,rot+4.5):
        v = trunk + U(9,14)*ray(ang)
        paint(vein,v,2.5+.35*np.sin(z/7))
    vein &= ~nd.binary_dilation(truth,iterations=1)
    blur = np.array([.79,1.03])*b
    fields = []
    shift = U(18,49)
    for k,s in enumerate(blur):
        strength = 1 + .085*np.sin(X/10+phi+2*k)+.06*np.cos(Z/7+rot+Y/11)
        strength -= dip*(1-.67*k)*gauss(Z-shift,3.5)
        source = strength*truth + (.24 if not k else 1.)*contam*vein
        obs = nd.gaussian_filter(source.astype('f'), s/spacing[::-1])
        eps = rng.standard_normal(shape,dtype='f')
        obs += noise*(.84*eps+.65*nd.gaussian_filter(eps,.68))
        obs += .025*np.sin(.57*Z+.32*X+rot+3*k)
        fields.append(obs)
    coords = np.rint(np.vstack(lines)).astype(int)
    coords = coords[((coords>=0)&(coords<shape[::-1])).all(1)]
    meta = dict(shape=shape, seed=root.tolist(), radius=R, spacing=spacing.tolist(),
                noise=noise,blur=blur.tolist(), direction=[0,0,1], half=12,budget=30)
    return meta, np.array(fields,'f'), truth, small & ~main, coords
