def candidates():
    # Discrete pairs of exposure locations relative to the reference.
    a,b = np.mgrid[-8:9,-8:9].reshape(2,-1)
    valid = ((a>0)|((a==0)&(b>0))) & (np.hypot(a,b)>=4.9) & (np.hypot(a,b)<=7.75)
    d = np.stack((a[valid],b[valid]),1)
    x = np.mgrid[-12:13,-12:13].reshape(2,-1).T
    u = np.repeat(x,len(d),axis=0)
    v = u+np.tile(d,(len(x),1))
    c = (u+v)/2
    r = np.linalg.norm(c,axis=1)
    along = abs(np.sum((v-u)*c,1))/np.linalg.norm(v-u,axis=1)
    ok = (along<.73*r)&(r>=3.9)&(r<=8.2)
    return u[ok],v[ok],c[ok],r[ok]


def index(x):
    return (x[...,1]%64)*64 + x[...,0]%64


U,V,C,RAD = candidates()
IU,IV,ID = map(index,(U,V,U-V))


def separate(images, anchor):
    # Profile out signed prior energy, then cluster on the remaining
    # matched-filter surfaces, retaining the two lobes of each pulse pair.
    ref = np.fft.rfft2(high(render(anchor).sum(1)))
    obs = np.fft.rfft2(high(images.astype(float)))
    ac = np.fft.irfft2(ref*ref.conj()).reshape(len(images),-1)
    cross = np.fft.irfft2(obs*ref.conj()).reshape(len(images),-1)/ac[:,:1]
    ac /= ac[:,:1]
    diff = cross-ac*cross[:,:1]
    def surface(mask):
        a = ac[mask].mean(0)
        d = diff[mask].mean(0)
        norm = 2+2*a[ID]-(a[IU]+a[IV])**2
        return (d[IU]+d[IV])/np.sqrt(norm.clip(.25))
    def score(ix):
        h = ac[:,IU[ix]]+ac[:,IV[ix]]
        power = (2+2*ac[:,ID[ix]]-h*h).clip(.25)
        val = diff[:,IU[ix]]+diff[:,IV[ix]]
        gain = 2*val/power
        ghost = cross[:,0]-.5*h*gain
        return val/np.sqrt(power),gain,ghost

    s = surface(slice(None))
    i = np.argmax(s)
    j = np.argmax(np.where(C@C[i]<-.72*RAD*RAD[i],s,-np.inf))
    for _ in range(3):
        margin = score(i)[0]-score(j)[0]
        left = margin>0
        if min(left.sum(),(~left).sum())<max(1,len(left)//5):
            left = np.argsort(np.argsort(-margin))<len(left)//2
        if not left.all() and left.any():
            i,j = (np.argmax(surface(mask)) for mask in (left,~left))
    out = anchor.copy()
    stroke = np.zeros_like(anchor[...,:2])
    gains = np.ones(len(out))
    ghosts = np.zeros(len(out))
    parts = [(i,left),(j,~left)]
    strengths = [score(k)[1][m].mean() if m.any() else 0 for k,m in parts]
    for group,(k,mask) in enumerate(parts):
        if not mask.any():
            continue
        _,amp,b = score(k)
        ghosts[mask] = np.median(b[mask])
        gains[mask] = .79 if group==np.argmin(strengths) else 1.21
        stroke[mask] = (U[k]-V[k])*.5
        # Conditional translation from the local correlation surface.
        offsets = np.mgrid[-2:3,-2:3].reshape(2,-1).T
        l,r = index(U[k]+offsets),index(V[k]+offsets)
        h = ac[:,l]+ac[:,r]
        val = (diff[:,l]+diff[:,r]) / np.sqrt((2+2*ac[:,ID[k],None]-h*h).clip(.25))
        logits = 14*val/np.maximum(.32,val.max(1,keepdims=True))-.38*np.sum(offsets**2,1)
        p = np.exp(logits-logits.max(1,keepdims=True))
        drift = (p@offsets)/p.sum(1,keepdims=True)
        out[mask,:,:2] += C[k]+drift[mask,None]
    out[...,:2] = out[...,:2].clip(3.6,59.4)
    return out,ghosts,gains,stroke.reshape(-1,2)
