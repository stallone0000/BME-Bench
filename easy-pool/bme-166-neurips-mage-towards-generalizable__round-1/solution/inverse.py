import numpy as np
from scipy.special import ndtr


def array(x):
    return x.detach().numpy()


def normalize(x, layer):
    d = x-x.mean(1,keepdims=True)
    inv = (np.mean(d*d,axis=1,keepdims=True)+layer.eps)**(-.5)
    z = d*inv
    gain = array(layer.weight)
    return z*gain+array(layer.bias), (z, inv*gain)


def reverse(a, saved):
    z, slope = saved
    a = a*slope[:,None,:]
    return a-a.mean(2,keepdims=True)-(a@z[:,:,None])*z[:,None,:]/z.shape[1]


class Packet:
    """Linearize one transmission scale with reverse accumulation of selected rows."""
    def __init__(self, model, i, indices, target, sigma):
        self.p = model.patch_sizes[i]
        self.k = len(indices)
        self.sd = sigma
        layer = model.patch_embedding_list[i]
        self.conv = layer.temporal_conv
        a,b = layer.to_dmodel[:2]
        self.w = array(a.weight)
        self.b = array(a.bias)
        self.norm = b
        s = layer.spectral_proj[0]
        self.spec = array(s.weight)[indices].copy()
        self.ids = indices
        bias = array(s.bias)+array(model.scale_embeds[i])+array(model.channel_embeds)
        self.y = (target-bias[:,indices][None,:,None,:]).reshape(-1,200//self.p,self.k)
        freq = np.arange(self.p//2+1)
        arg = np.outer(freq,np.arange(self.p))*(2*np.pi/self.p)
        self.cs = np.cos(arg).astype('f')/self.p
        self.sn = -np.sin(arg).astype('f')/self.p

    def linear(self, data, part):
        x = data.reshape(-1,self.p)
        h = x
        cache = []
        for j in range(0,9,3):
            kernel,norm = self.conv[j:j+2]
            a,b,c = array(kernel.weight).ravel()
            m = h*b+array(kernel.bias)
            m[:,1:] += a*h[:,:-1]
            m[:,:-1] += c*h[:,1:]
            v, saved = normalize(m,norm)
            phi = ndtr(v)
            h = v*phi
            cache.append((a,b,c,saved,phi+v*.39894228*np.exp(-.5*v*v)))
        z, saved = normalize(h@self.w.T+self.b, self.norm)
        re,im = x@self.cs.T, x@self.sn.T
        mag = np.hypot(re,im)
        res = z[:,self.ids] + mag@self.spec.T-self.y[part].reshape(-1,self.k)
        # LayerNorm Jacobian restricted to the surviving coordinates.
        u,g = saved
        j = self.w[self.ids]-self.w.mean(0)-u[:,self.ids,None]*(u@self.w)[:,None,:]/64
        j *= g[:,self.ids,None]
        for a,b,c,s,gelu in reversed(cache):
            j = reverse(j*gelu[:,None,:],s)
            m = b*j
            m[:,:,1:] += c*j[:,:,:-1]
            m[:,:,:-1] += a*j[:,:,1:]
            j = m
        inv = 1/np.maximum(1e-7,mag)
        j += (self.spec*(re*inv)[:,None,:])@self.cs
        j += (self.spec*(im*inv)[:,None,:])@self.sn
        return res,j


def fourier_space(matrix, rhs):
    """Particular solution and free directions, with truncated rank per lead."""
    from scipy.linalg import solve_triangular
    from scipy.linalg.lapack import dtrcon

    q, r = np.linalg.qr(matrix, mode="complete")
    k = matrix.shape[-1]
    roots, spaces = [], []
    for orth, tri, data in zip(q, r[:, :k], rhs):
        # Screen before dividing. Near aliasing, even a consistent system
        # can amplify single-precision rounding more than the radio noise.
        reciprocal, info = dtrcon(tri)
        if info == 0 and reciprocal > 1e-4:
            coeff = solve_triangular(tri, data, trans="T")
            roots.append(orth[:, :k] @ coeff)
            spaces.append(orth[:, k:])
        else:
            left, singular, right = np.linalg.svd(tri)
            rank = np.count_nonzero(singular > 1e-4)
            vectors = orth[:, :k] @ left
            roots.append(vectors[:, :rank] @ ((right[:rank] @ data) / singular[:rank]))
            # Fit the unresolved modes from telemetry alongside the nullspace.
            spaces.append(np.column_stack((orth[:, k:], vectors[:, rank:])))
    sizes = np.array([b.shape[1] for b in spaces])
    basis = np.zeros((*matrix.shape[:2], sizes.max()), dtype="f")
    for dst, src in zip(basis, spaces):
        dst[:, :src.shape[1]] = src
    return np.stack(roots), basis, sizes


def recover(model, received, indices, side, sigma):
    blocks = received.reshape(-1,200)
    packets = [Packet(model,i,*items) for i,items in enumerate(zip(indices,side,sigma))]
    out = np.nan_to_num(blocks)
    # Smoothness precision over one second, weak level anchor.
    eye = np.eye(200,dtype='f')
    d1,d2 = (np.diff(eye,n=k,axis=0) for k in (1,2))
    precision = .005*eye + d1.T@d1 + .5*d2.T@d2
    from scipy.ndimage import convolve1d
    filt = convolve1d(eye,np.array([1,4,6,4,1])/16,axis=-1)
    padded = np.pad(filt, ((0,0),(1,1)),mode="edge")
    speed = (padded[:,2:] - padded[:,:-2])*.5
    load = padded[:,2:] + padded[:,:-2] - 2.45*filt
    template = getattr(model, '_template', np.zeros_like(received)).reshape(-1,200)
    # Real Fourier stopband basis, DC and Nyquist only occur once.
    f = np.fft.rfftfreq(800,.005)
    phase = np.outer(np.arange(800),f[(f>75)|(f<.5)])*(2*np.pi/200)
    stop = np.column_stack([np.cos(phase), np.sin(phase[:,1:-1])])/20
    for start in range(0,len(blocks),24):
        part = slice(start,start+24)
        x = out[part]
        n = len(x)
        ii = np.arange(n)[:,None]
        missing = np.where(np.isnan(blocks[part]))[1].reshape(n,-1)
        P = precision[missing[:,:,None],missing[:,None,:]]
        base = (x@precision)[ii,missing]
        # Eliminate stopband and intact samples before nonlinear refinement.
        lost = np.where(np.isnan(blocks[part].reshape(-1,800)))[1].reshape(n//4,320)
        rhs = -x.reshape(-1,800) @ stop
        root, basis, sizes = fourier_space(stop[lost], rhs)
        unused = np.where(np.arange(basis.shape[2]) >= sizes[:, None])
        local = basis.reshape(n,80,-1)
        adj = basis.transpose(0,2,1).copy()

        def constrained_step(A,b,energy=False):
            H = adj@(A@local).reshape(n//4,320,-1)
            H[unused[0], unused[1], unused[1]] = 1
            g = adj@b.reshape(n//4,320,1)
            if not energy:
                return (basis@np.linalg.solve(H,g)).reshape(n,80)
            # Orthogonal to known samples and stop band, enforce unit energy
            # using the current information metric in the remaining subspace.
            u = adj @ x[ii,missing].reshape(n//4,320,1)
            step,normal = np.linalg.solve(H,np.concatenate((g,u),axis=2)).transpose(2,0,1)
            err = (np.square(x.reshape(-1,800).astype('d')).sum(1)-800)*.5
            dot = lambda v: (u[...,0]*v).sum(1)
            step += normal*((err-dot(step))/dot(normal))[:,None]
            return (basis@step[:,:,None]).reshape(n,80)

        x[ii,missing] = root.reshape(n,80)
        x[ii,missing] -= constrained_step(P,base+(P@x[ii,missing,None])[...,0])
        # Two local nuisance directions per second. Eliminate them before
        # coupling all four blocks through the whole-epoch Fourier basis.
        theta = np.zeros((n,2),dtype='f')
        transfer = np.stack([mat[missing].transpose(0,2,1) for mat in (filt,speed,load)])
        prior = np.array([25.,90.],dtype='f')
        center = np.array([0.,.065],dtype='f')
        # A common initial noise floor prevents a small number of precise
        # words from dominating the fit before packet support is known.
        for cutoff in [.04,.03,.02,.014,.01,.006,.003,.002,.001,.0004,.00015,.00006,0,0,0,0]:
            nuisance = np.stack((x@speed,x@load),axis=-1)
            filtered = x@filt + (nuisance@theta[:,:,None])[...,0] - template[part].astype("f")
            projection = np.empty((n,200,82),dtype='f')
            projection[:,:,:80] = transfer[0]+sum(theta[:,k,None,None]*transfer[k+1] for k in range(2))
            projection[:,:,80:] = nuisance
            A = np.zeros((n,82,82),dtype='f')
            A[:,:80,:80] = P
            A[:,80:,80:] = np.diag(prior)
            b = base+(P@x[ii,missing,None])[...,0]
            b = np.column_stack((b,(theta-center)*prior))
            linear = []
            anchors = []
            for packet in packets:
                r,j = packet.linear(filtered,part)
                group = (r.reshape(len(r),-1,4)**2).mean(-1)
                fine = packet.sd[::4] < .0001
                anchors.append(group[:,fine].reshape(n,-1))
                linear.append((r,j,group,fine))
            # Eleven high-resolution packets per second share a fault budget.
            # Low-resolution words have independent packet faults instead.
            values = np.concatenate(anchors,1)
            cut = np.partition(values,-2,axis=1)[:,-2:]
            limit = np.min(cut,axis=1,keepdims=True)
            for packet,(r,j,group,fine),value in zip(packets,linear,anchors):
                noise = np.maximum(packet.sd[::4].astype("f"),cutoff/3)
                weight = 1/(noise**2+group/9)
                if cutoff <= .001:
                    weight[:,fine] = ((value<limit).reshape(len(r),-1)/noise[fine]**2)
                    weight[:,~fine] = np.where(group[:,~fine] < 9*noise[~fine]**2, 1/noise[~fine]**2, 0)
                weight = np.repeat(weight,4,axis=1)
                # Chain the centered low-pass response before assembling the
                # per-second information blocks. QR couples all four seconds.
                j = j@projection.reshape(-1,packet.p,82)
                jt = (j*weight[:,:,None]).transpose(0,2,1)
                A += jt.reshape(n,-1,82,packet.k).transpose(0,2,1,3).reshape(n,82,-1)@j.reshape(n,-1,82)
                b += (jt@r[:,:,None]).reshape(n,-1,82).sum(1)
            cross = A[:,:80,80:]
            cond = np.linalg.solve(A[:,80:,80:], A[:,80:,:80])
            offset = np.linalg.solve(A[:,80:,80:], b[:,80:,None])
            delta = constrained_step(A[:,:80,:80]-cross@cond, b[:,:80]-(cross@offset)[...,0],cutoff <= .001)
            step = .78 if cutoff > .004 else 1.
            theta -= step*(offset-cond@delta[:,:,None])[...,0]
            theta[:] = np.clip(theta,[-.2,0],[.2,.175])
            x[ii,missing] -= step*delta
    # Commit on the energy sphere before updating the persistent predictor.
    result = out.reshape(received.shape)
    holes = np.isnan(received)
    known = np.where(holes, 0., received.astype("d"))
    budget = 800 - np.sum(known**2, axis=-1)
    estimate = result[holes].reshape(19,320).astype("d")
    estimate *= np.sqrt(budget.ravel() / np.sum(estimate**2, axis=1))[:,None]
    result[holes] = estimate.ravel()
    ref = result.astype('d')
    spec = np.fft.rfft(ref-ref.mean(axis=1,keepdims=True))
    spec[...,:16] = spec[...,65:] = 0
    model._template = .62*template.reshape(received.shape)+.19*np.fft.irfft(spec,n=800)
    return result
