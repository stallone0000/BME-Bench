import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter

# native pitch, thickness, blur, noise, contrast, walk, localization,
# dropout, doublets, axial crowding, streak, elliptical shear
REGIMES = [
 (.80,2.0,.82, 7, 60,.35,1.0,.10,.24,.25,2,.30),
 (.68,1.2,.95, 9, 56,.30,1.1,.19,.25,.30,2,.32),
 (.72,3.8,.74, 8, 62,.74,1.4,.13,.32,.25,2,.40),
 (.82,2.1,.92,11, 48,.47,1.2,.11,.28,.25,2,.35),
 (.72,2.5,.83, 8, 56,.83,1.4,.17,.22,.35,3,.43),
 (.65,1.6,1.2, 8, 60,.44,1.1,.14,.35,.25,3,.37),
 (.78,2.2,.85, 8, 61,.55,1.3,.14,.50,.55,3,.37),
 (.76,2.3,.75, 9, 58,.62,1.3,.22,.28,.32,2,.32),
 (.72,1.8,.82, 8, 60,.56,1.1,.14,.32,.40,7,.36),
 (.83,2.6,.90, 8, 56,.49,1.3,.13,.40,.65,3,.40),
 (.69,1.5,1.0, 9, 55,.60,1.2,.18,.33,.28,4,.50),
 (.77,3.2,.88,10, 54,.71,1.3,.15,.35,.48,4,.42),
]


def generate(seed, regime, index):
    rng = np.random.default_rng([seed,regime,index])
    u, n = rng.uniform, rng.normal
    p,d,b,s,c,m,j,drop,dup,ax,streak,tilt = REGIMES[regime]
    Z,H,W = 18,120,144
    y,x = np.mgrid[:H,:W]+.5
    base = u(-30,0) + 4*np.sin(x/16+y/21+u(0,5))
    field = gaussian_filter(n(size=(Z,H,W)),(.7,3,3))*38
    phantom = np.zeros_like(field)
    phase = u(0,6)
    shifts = n(size=(Z,2))*m*.42
    shifts[:,0] += np.sin(np.arange(Z)*.9+phase)*m
    jump = np.random.default_rng([seed,regime,index,812])
    shifts += jump.normal(size=(Z,2))*.53
    shifts[jump.integers(2,Z-2):] += jump.uniform(-1.35,1.35,2)
    proposals = [[] for z in range(Z)]
    truth = []
    oid = 0

    def insert(origin,start,L,tube=False):
        nonlocal oid
        oid += 1
        velocity = u(-m,m,2)
        radii = u(3.4,5.3,2)/p
        corr = u(-tilt,tilt)
        if tube:
            radii *= .82
        level = c*u(.84,1.19)
        offset = u(-.20,.20)
        bias = n(size=2)*.07
        sections, candidates = [], []
        for i in range(L):
            z = start+i
            f = i-(L-1)/2
            t = 2*(f+offset)/L
            center = origin+velocity*f+shifts[z]
            taper = 1+.052*np.sin(i*1.2+phase) if tube else np.sqrt(1-t*t)
            a,e = radii*taper*(1+n(size=2)*.018)
            sections.append((z,center,a,e,taper))
            if (tube or 0<i<L-1) and u()<drop:
                continue
            for _ in range(1+int(u()<dup)):
                q = n(size=2)
                xy = center+j*q
                wh = 2*np.array([a,e])*np.exp(np.clip(bias+n(size=2)*.14,-.4,.4))
                score = np.clip(.54+.24*taper-.08*np.linalg.norm(q)+n()*.14,.08,.98)
                candidates.append((z,xy,wh,score))

        # Leave the entire continuous object inside the acquisition.
        # Translate its whole trajectory, including all detector offsets.
        lower = np.min([xy-[a,e] for _,xy,a,e,_ in sections],axis=0)
        upper = np.max([xy+[a,e] for _,xy,a,e,_ in sections],axis=0)
        shift = np.maximum(.1-lower,0)-np.maximum(upper-[W-.1,H-.1],0)
        for z,xy,wh,score in candidates:
            proposals[z].append([*(xy+shift),*wh,score])
        for z,center,a,e,taper in sections:
            center = center+shift
            cx,cy = center
            sl = np.s_[max(0,int(cy)-13):int(cy)+14,max(0,int(cx)-13):int(cx)+14]
            X,Y = (x[sl]-cx)/a,(y[sl]-cy)/e
            r = np.sqrt((X*X+Y*Y-2*corr*X*Y)/(1-corr**2))
            density = level*(.82+.18*taper)*ndtr((1-r)*np.sqrt(a*e)/b)
            target = phantom[z][sl]
            np.maximum(target,density,out=target)
            if not tube:
                truth.append([oid,z,cx-a,cy-e,cx+a,cy+e])

    sites = np.array([(a,b) for a in (18,54,90,126) for b in (20,60,100)],float)
    rng.shuffle(sites)
    def length():
        return int(np.clip(round(u(9,15)/d),3,9))
    for k,site in enumerate(sites):
        site += u(-2,2,2)
        if k < 3:
            L = int(rng.integers(5,16))
            insert(site,int(rng.integers(Z-L+1)),L,True)
        elif k < 9:
            L,M = length(),length()
            if u()<ax:
                start = int(rng.integers(Z-L-M+1))
                delta = np.array([u(2,5),u(-3,3)])
                insert(site-delta,start,L)
                insert(site+delta,start+L,M)
            else:
                start = int(rng.integers(Z-max(L,M)+1))
                delta = np.array([u(6,8),u(-3,3)])
                insert(site-delta,start,L)
                insert(site+delta,start,M)
        else:
            L = length()
            insert(site,int(rng.integers(Z-L+1)),L)
    for z in range(Z):
        field[z] += base+phantom[z]+streak*np.sin((x*.21+y*.33)+phase+.45*z)
        noise = n(size=(H,W))
        field[z] += s*(.86*noise+.48*gaussian_filter(noise,.7))
        for _ in range(int(rng.integers(0,4))):
            proposals[z].append([u(9,W-9),u(9,H-9),u(6,15),u(6,15),u(.10,.72)])
        rng.shuffle(proposals[z])
    packed = np.array([[z,*row] for z,frame in enumerate(proposals) for row in frame],np.float32)
    return (np.clip(field,-200,300).astype(np.float32),packed,np.array([p,p,d,b])),np.asarray(truth)
