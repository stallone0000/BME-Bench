"""Seeded optical simulations, in reference (z,y,x) and detector (round,colour) order."""
from itertools import combinations
import numpy as np

# shape, N, scale, dropout, contamination, read SD, background, bleed, paired fraction, drift
FIELDS = {
    'compact': (4,96,112,410,130,.045,.31,1.5,8,.03,.06,2),
    'shear': (5,128,124,510,125,.05,.36,2,9,.04,.09,4),
    'dim': (5,144,136,520,94,.045,.29,1.4,6,.03,.04,2),
    'crowded': (5,126,132,740,141,.045,.32,1.6,7,.03,.21,3),
    'bleed': (4,128,144,571,132,.05,.37,2,9,.105,.08,2),
    'debris': (5,148,130,600,135,.05,.60,1.6,7,.035,.07,3),
    'dropout': (5,150,150,698,138,.073,.29,1.5,7,.03,.05,2),
    'read_noise': (4,144,156,620,143,.048,.34,3.4,12,.04,.05,3),
    'axial_crop': (4,136,132,520,132,.052,.35,1.8,8,.04,.09,2),
    'gain_spread': (5,138,146,590,130,.047,.32,1.7,7,.035,.08,3),
    'long_drift': (5,144,160,621,128,.052,.31,1.6,8,.03,.07,5),
    'large_panel': (5,160,160,928,136,.05,.38,1.5,7,.04,.11,3),
}


def panel(r, k):
    choices = list(combinations(range(21),4))
    while True:
        r.shuffle(choices)
        used, rows = set(), []
        for bits in choices:
            triples = set(combinations(bits,3))
            if used.isdisjoint(triples):
                rows.append(bits)
                used.update(triples)
                if len(rows) == k:
                    return np.eye(21,dtype='f')[rows].sum(1)


def patch(p, sigma, shape):
    start = np.maximum(0,np.floor(p-4*sigma).astype(int))
    end = np.minimum(shape,np.ceil(p+4*sigma).astype(int)+1)
    slices = tuple(map(slice,start,end))
    coords = np.ogrid[slices]
    return slices, np.exp(-.5*sum(((a-b)/s)**2 for a,b,s in zip(coords,p,sigma)))


def acquire(name):
    i = list(FIELDS).index(name)
    r = np.random.default_rng(471093+137*i)
    z,h,w,n,scale,drop,c,noise,bg,bleed,pairs,drift = FIELDS[name]
    size = np.array([h,w])
    coeff = r.uniform(-1,1,(7,2,3))*[drift,.64,.64]
    if name == 'shear':
        coeff[:,:,1:] *= 1.65
    coeff[0] = 0
    def shift(j, pos):
        return coeff[j,:,0]+(2*pos/(size-1)-1)@coeff[j,:,1:].T

    y,x = np.indices((h,w))
    fid = np.empty((7,h,w),'f')
    anchors = np.mgrid[8:h-7:9,8:w-7:9].reshape(2,-1).T
    anchors = anchors+r.uniform(-2.8,2.8,anchors.shape)
    for j in range(7):
        frame = 16+4*np.sin(y/23+x/30+j)
        points = anchors+shift(j,anchors)
        for p in np.vstack((points,r.uniform(6,size-6,(3,2)))):
            if r.random() < .035:
                continue
            sl,g = patch(p,np.array([1.14,1.14]),size)
            frame[sl] += r.uniform(1800,3400)*g
        fid[j] = r.poisson(frame)

    codes = panel(r, [210,223,231,241,235,220,229,245,234,238,225,250][i])
    psf = np.array([.66+i%3*.035,1.06+i%4*.035,1.06+i%4*.035])
    gains = r.uniform(.66,1.39,21) if name=='gain_spread' else r.uniform(.88,1.2,21)
    mix = r.uniform(.3*bleed,bleed,(3,3))
    np.fill_diagonal(mix,1)
    mask = np.broadcast_to(1+(y//29)*7+x//27,(z,h,w)).astype('i')
    mask[:,(y<4)|(x<4)|(y>=h-4)|(x>=w-4)] = 0
    m = int(n*c)
    pad = 6+drift
    pos = r.uniform([.22,pad,pad],[z-1.22,h-pad,w-pad],(n+m,3))
    if name=='axial_crop':
        pos[:n,0] = r.uniform(.01,z-1.01,n)
    q = int(n*pairs/2)
    theta = r.uniform(0,2*np.pi,q)
    pos[q:2*q,1:] = pos[:q,1:]+2.25*np.stack([np.sin(theta),np.cos(theta)],1)
    cells = mask[tuple(np.floor(pos[:n]+.5).astype(int).T)]
    weights = r.gamma(.8,1,(mask.max()+1,209))
    labels = np.array([r.choice(209,p=a/a.sum()) for a in weights[cells]])
    while True:
        bits = codes[labels]*(r.random((n,21))>=drop)
        one = np.sum(bits.sum(1)==3)
        if .10*n<=one<=.30*n and np.sum(bits.sum(1)<3)<=.05*n:
            break
    while True:
        junk = np.zeros((m,21))
        for row in junk:
            row[r.choice(21,r.choice([1,2,3],p=[.54,.42,.04]),replace=False)] = 1
        if np.sum((junk@codes[:209].T).max(1)==3)<=min(.021*n,.12*one):
            break
    amplitude = scale*np.clip(np.exp(r.normal(0,.42,n+m)),.37,2.7)
    peaks = np.vstack((bits,junk))*amplitude[:,None]*np.exp(r.normal(0,.135,(n+m,21)))*gains
    peaks = peaks.reshape(-1,7,3)@mix.T
    raw = np.empty((z,21,h,w),'f')
    for j in range(7):
        image = np.zeros((3,z,h,w))
        for ch in range(3):
            image[ch] = bg*(1+.28*np.sin(y/19+j)+.2*np.cos(x/22+ch+j))
        moved = pos.copy()
        moved[:,1:] += shift(j,pos[:,1:])
        for p,v in zip(moved,peaks[:,j]):
            if v.any():
                sl,g = patch(p,psf,(z,h,w))
                image[(slice(None),)+sl] += v[:,None,None,None]*g
        raw[:,3*j:3*j+3] = (r.poisson(image)+r.normal(0,noise,image.shape)).swapaxes(0,1)
    return fid,raw,(codes,209,psf,gains,mix,noise,mask),(coeff,pos[:n],labels,amplitude[:n],cells)
