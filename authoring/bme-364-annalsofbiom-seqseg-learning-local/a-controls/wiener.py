
from scipy import ndimage as nd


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
    G = nd.gaussian_filter
    from scipy import fft
    # Two-channel Wiener inverse with frequency-dependent smoothing.
    early,late = G(a,.62),G(b,.62)
    venous = np.clip((late-early-.12)*3.6,0,1)*np.clip((.45-early)*6,0,1)
    a -= .15*venous
    b -= .7*venous
    a /= np.clip(nd.maximum_filter(early,7)+.035,.78,1.14)
    b /= np.clip(nd.maximum_filter(late,7)+.045,.8,1.14)
    z,y,x = [fft.fftfreq(n).astype('f') for n in a.shape]
    def transfer(sigma):
        return np.exp(-2*np.pi**2*((sigma[0]*z[:,None,None])**2+
                    (sigma[1]*y[None,:,None])**2+(sigma[2]*x)**2)).astype('f')
    A,B = transfer(s),transfer(t)
    reg = .012+.083*(1-A)**2
    u = fft.ifftn((fft.fftn(a)*A+fft.fftn(b)*B)/(A*A+B*B+reg)).real
    mask = (u>.48) & (early>.16) & support
    mask = nd.binary_fill_holes(mask) & support
    result = np.zeros((len(patches),)+(2*meta['half']+1,)*3,'f')
    for p,(g,l) in zip(result,slices):
        p[l] = mask[g]
    return result


Segmentation.reconstruct = reconstruct
