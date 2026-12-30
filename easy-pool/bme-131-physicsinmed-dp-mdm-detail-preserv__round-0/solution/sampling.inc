from scipy.ndimage import gaussian_filter


def tv(x, weight, n=8):
    """Projected dual iterations for spatially weighted TV."""
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    z = x
    for _ in range(n):
        a += .123*(z-np.roll(z,1,0))
        b += .123*(z-np.roll(z,1,1))
        scale = np.maximum(1,np.sqrt(abs(a)**2+abs(b)**2)/weight)
        a /= scale
        b /= scale
        z = x - a - b + np.roll(a,-1,0) + np.roll(b,-1,1)
    return z


class Prior:
    def __init__(self, scan):
        self.noise = np.mean(scan['noise'])
        self.previous = None
        h,w = scan['shot'].shape
        v,u = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
        self.basis = np.polynomial.chebyshev.chebvander2d(u,v,[9,9]).reshape(-1,100)
        self.phase = None
        # Suppress high-order phase drift in sparsely sampled views.
        i,j = np.indices((10,10))
        self.penalty = np.diag(.003 + .12*((i*i+j*j).ravel()/81)**3)

    def estimate(self,image,k,band,sigma,step,stage,correct):
        t = step*6+stage*2+int(correct)
        beta = min(.85,t/(t+5))
        prev = self.previous
        self.previous = image
        z = image if prev is None else image+beta*(image-prev)
        blur = max(1.65,3.1-.18*step)
        low = gaussian_filter(z,blur)
        phase = low/(abs(low)+1.e-8)
        # A global, smooth object phase is shared by all receiving coils.
        if step>=3:
            if self.phase is None:
                self.phase = np.full_like(phase,np.exp(1j*np.angle(z.sum())))
            if not correct and stage == 0:
                idx = abs(z).ravel()>.12
                A = self.basis[idx]
                ref = self.phase
                y = np.angle(z*ref.conj()).ravel()[idx]
                w = abs(z).ravel()[idx]**2
                wt = A.T*w
                coef = np.linalg.solve(wt@A+self.penalty,wt@y)
                self.phase = ref*np.exp(1j*(self.basis@coef).reshape(z.shape))
            phase = self.phase.astype(z.dtype)
        mag = np.maximum(0,(z*phase.conj()).real)
        # Separate edge scales for structural and detail scores.
        strength = .026*(.745**step)+.135*self.noise
        if step >= 3:
            edge = np.hypot(mag-np.roll(mag,1,0),mag-np.roll(mag,1,1))
            strength = strength*(1.1,1.,.84)[stage]*(.115+1.35/(1+(edge/((.055,.044,.033)[stage]+sigma))**2))
        clean = tv(mag,strength)
        clean = np.maximum(0,clean-.00004)
        target = clean*phase*np.minimum(1.,abs(low)/.045)
        frac = .5 if correct else 1-(.004/.08)**(2/24) if step<24 else 1
        return image+(target-image)/frac
