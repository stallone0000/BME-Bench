
from scipy import ndimage as nd
from functools import partial


def reconstruct(self, tree, patches, meta):
    from runner import region
    second = Segmentation(meta['shape'])
    slices = []
    for center,block in patches:
        g,l,low = region(center,meta['shape'],meta['half'])
        slices.append((g,l))
        arr = block[1][l]
        second.add_segmentation(arr,low,arr.shape[::-1])
    a,b = [(v.assembly-.12)/.76 for v in (self,second)]
    support = self.n_updates>0
    a[~support] = b[~support] = 0
    s,t = np.array(meta['blur'])[:,None]/meta['spacing'][::-1]
    G = partial(nd.gaussian_filter, truncate=3.)
    # Restrict the expensive PSF operations to the observed field.
    box = nd.find_objects(((a+b)>.87).astype('B'))
    roi = tuple(slice(max(0,j.start-5),j.stop+5) for j in box[0])
    a,b,support = a[roi].copy(),b[roi].copy(),support[roi]
    # A bolus deficit affects multiple branches at a common table position.
    # Estimate it using the upper tail of enhancement in each cross section,
    # measured relative to neighbouring sections and the delayed maximum.
    def envelope(vol):
        u = G(vol,.64).reshape(len(vol),-1)
        return nd.gaussian_filter1d(np.partition(u,-16)[:,-16:].mean(1),.9)
    high,delayed = envelope(a),envelope(b)
    loss = np.clip(nd.maximum_filter1d(high,17)-high-.06,0,.43)
    loss = np.minimum(loss,np.maximum(0,delayed-high+.06))
    loss *= np.clip((delayed-.5)*4,0,1)
    a /= 1-.98*loss[:,None,None]
    b /= 1-.37*loss[:,None,None]
    # Estimate phase-specific plateau strength, with attenuation for
    # delayed-only structures. Preserve strong early responses across dips.
    early,late = G(a,.65),G(b,.65)
    vein = np.clip((late-early-.13)*3,0,1)*np.clip((.42-early)*6,0,1)
    a -= .16*vein
    b -= .68*vein
    g = np.clip(nd.maximum_filter(early,7)+.034,.89,1.13)
    f = np.clip(nd.maximum_filter(late,7)+.041,.88,1.12)
    # Inside a thick segment, partial volume is modest. Use its
    # measured plateau even through deep longitudinal attenuation.
    bulk = nd.uniform_filter((late>.54).astype('f'),5)
    g = np.where(bulk>.45,np.clip(nd.maximum_filter(early,(3,5,5)),.58,1.12),g)
    f = np.where(bulk>.45,np.clip(nd.maximum_filter(late,(3,5,5)),.71,1.12),f)
    x = np.clip(3*(.6*early/g+.4*late/f-.285-.42*vein),0,1)
    # Regularized nonlinear inverse, gradual binary sharpening.
    for i in range(7):
        v,w = G(x,s),G(x,t)
        if i in (2,5):
            # Estimate the slowly varying gains on confident interior
            # support, shrunk towards nominal in unresolved branches.
            g = np.clip((G(a*v*v,1.6)+.039)/(G(v*v*v,1.6)+.039),.6,1.15)
            f = np.clip((G(b*w*w,1.6)+.039)/(G(w*w*w,1.6)+.039),.75,1.15)
        grad = .55*G(a/g-v,s)+.45*G(b/f-w,t)
        x = np.clip(x + 1.91*grad + (.01+.018*i)*(x-.47)
                    + .33*(G(x,.66)-x),0,1)
    # Extend the low-contrast allowance to adjacent thin branches.
    deficit = nd.maximum_filter1d(loss,5)[:,None,None]
    threshold = .348+.145*np.clip(bulk*3,0,1)
    threshold -= .29*np.maximum(0,deficit-.12)*(1.-bulk)
    mask = (x>threshold) & (early>.14) & support
    mask = nd.binary_fill_holes(mask) & support
    full = np.zeros(meta["shape"],bool)
    full[roi] = mask
    result = np.zeros((len(patches),)+(2*meta['half']+1,)*3,'f')
    for p,(g,l) in zip(result,slices):
        p[l] = full[g]
    return result


Segmentation.reconstruct = reconstruct
