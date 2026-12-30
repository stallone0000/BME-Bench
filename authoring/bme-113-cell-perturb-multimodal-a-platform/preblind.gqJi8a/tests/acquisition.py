import numpy as np
from itertools import combinations

# name, planes, height, width, sources, median, dropout, clutter, read, lateral, axial, paired fraction
REGIMES = [
 ('sparse',4,112,128,310,135,.045,.30,1.7,1.12,.64,.03),
 ('dim',5,144,128,455,91,.053,.38,2.4,1.14,.67,.05),
 ('shear',4,128,144,490,121,.055,.44,2.,1.16,.60,.06),
 ('pairs',5,144,144,590,127,.05,.32,2.,1.09,.65,.23),
 ('dropout',5,136,160,530,132,.081,.36,1.8,1.15,.66,.04),
 ('debris',4,144,136,495,123,.06,.59,2.2,1.12,.63,.06),
 ('thin',4,96,160,445,113,.052,.40,2.,1.05,.57,.07),
 ('bleed',5,128,136,500,116,.054,.37,2.,1.12,.68,.07),
 ('drift',4,144,144,549,123,.057,.37,2.,1.10,.64,.05),
 ('broad',5,152,136,515,121,.055,.38,2.,1.26,.72,.06),
 ('dense',5,160,160,945,130,.048,.31,1.8,1.08,.63,.09),
 ('mixed',5,144,152,630,111,.063,.47,2.3,1.14,.65,.10),
]


def panel(r,k):
    words = [a for a in combinations(r.permutation(21),4) if sum(a)%21==0]
    used, rows = set(), []
    for i in r.permutation(len(words)):
        triples = set(combinations(words[i],3))
        if used.isdisjoint(triples):
            rows.append(words[i])
            used.update(triples)
            if len(rows)==k:
                return np.eye(21,dtype='f')[rows].sum(1)
    raise ValueError('panel size')


def field(index):
    name,z,h,w,n,scale,p,c,noise,s,t,pair = REGIMES[index]
    r = np.random.default_rng(791917+index*697)
    hw = np.array([h,w])
    y,x = np.indices((h,w))
    coeff = r.uniform(-1,1,(7,2,3))
    coeff[:,:,0] *= 5.2 if name=='drift' else 2.6
    coeff[:,:,1:] *= 1.55 if name=='shear' else .64
    coeff[0]=0

    def moved(q,j):
        return q+coeff[j,:,0]+(2*q/(hw-1)-1)@coeff[j,:,1:].T

    ref = r.uniform(7,hw-8,(84,2))
    strength = r.uniform(510,970,len(ref))
    fid = []
    for j in range(7):
        f = 23+7*np.sin(x/35+j)+.05*y
        for a,b in zip(np.vstack((moved(ref,j),r.uniform(4,hw-5,(6,2)))),
                       np.r_[strength*r.uniform(.77,1.23,len(ref)),r.uniform(400,850,6)]):
            if r.random()<(.14 if name=='drift' else .05):
                continue
            f += b*np.exp(-((y-a[0])**2+(x-a[1])**2)/2.55)
        fid.append(r.poisson(f)+r.normal(0,2,f.shape))

    codes = panel(r,210+(index*17)%41)
    mask = (1+(y//26)*8+(x//26)).astype('i')
    mask[(y<4)|(x<4)|(y>=h-4)|(x>=w-4)]=0
    mask = np.repeat(mask[None],z,axis=0)
    m = int(n*c)
    q = r.uniform([.12,8,8],[z-1.12,h-9,w-9],(n+m,3))
    for i in range(int(n*pair/2)):
        phi = r.uniform(0,2*np.pi)
        q[2*i+1] = q[2*i]+np.r_[r.uniform(-.25,.25),r.uniform(1.1,2.65)*np.array([np.cos(phi),np.sin(phi)])]
    q[:,0] = q[:,0].clip(0,z-1)
    cells = mask[tuple(np.floor(q[:n]+.5).astype(int).T)]
    assert cells.min()>0
    fav = r.integers(209,size=(mask.max()+1,14))
    labels = np.where(r.random(n)<.45,fav[cells,r.integers(14,size=n)],r.integers(209,size=n))
    while True:
        bits = np.zeros((n+m,21))
        bits[:n] = codes[labels]*(r.random((n,21))>=p)
        for row in bits[n:]:
            row[r.choice(21,r.choice([1,2,3],p=[.54,.42,.04]),replace=False)]=1
        lost = 4-bits[:n].sum(1)
        single = (lost==1).sum()
        conf = ((bits[n:]@codes[:209].T).max(1)==3).sum()
        if .1*n<=single<=.30*n and (lost>=2).sum()<=.05*n and conf<=min(.021*n,.12*single):
            break
    amp = scale*np.exp(r.normal(0,.42,n+m)).clip(.37,2.7)
    gains = r.uniform(.78,1.25,21)
    mix = r.uniform(.015,.107 if name=='bleed' else .06,(3,3))
    np.fill_diagonal(mix,1.)
    peaks = bits*amp[:,None]*np.exp(r.normal(0,.135,bits.shape))*gains
    peaks = peaks.reshape(-1,7,3)@mix.T
    raw = np.empty((z,21,h,w),'f')
    for b in range(21):
        raw[:,b] = r.uniform(12,24)+4*np.sin(y/31+b)+3*np.cos(x/28-b)+np.arange(z)[:,None,None]
    for j in range(7):
        for i in np.flatnonzero(peaks[:,j].max(1)):
            a,b = moved(q[i,1:],j)
            u,v = max(0,int(a)-5),max(0,int(b)-5)
            patch = np.s_[u:int(a)+7,v:int(b)+7]
            lateral = np.exp(-.5*((y[patch]-a)**2+(x[patch]-b)**2)/s**2)
            axial = np.exp(-.5*((np.arange(z)-q[i,0])/t)**2)
            raw[:,3*j:3*j+3,patch[0],patch[1]] += (axial[:,None]*peaks[i,j])[...,None,None]*lateral
    for plane in raw:
        plane[:] = r.poisson(plane)+r.normal(0,noise,plane.shape)
    return (np.array(fid,'f'),raw,codes,np.array([t,s,s]),gains,mix,noise,mask,
            (coeff,q[:n],labels,amp[:n],cells))
