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
        self.y = target.reshape(-1,200//self.p,self.k)
        self.bias = np.repeat(bias[:,indices],4,axis=0)[:,None,:]
        freq = np.arange(self.p//2+1)
        arg = np.outer(freq,np.arange(self.p))*(2*np.pi/self.p)
        self.cs = np.cos(arg).astype('f')/self.p
        self.sn = -np.sin(arg).astype('f')/self.p

    def linear(self, data):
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
        res = z[:,self.ids] + mag@self.spec.T+self.bias.repeat(200//self.p,axis=1).reshape(-1,self.k)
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
    n = 76
    x = out
    ii = np.arange(n)[:,None]
    missing = np.where(np.isnan(blocks))[1].reshape(n,80)
    P = precision[missing[:,:,None],missing[:,None,:]]
    base = (x@precision)[ii,missing]
    lost = np.where(np.isnan(received[0]))[1].reshape(19,320)
    root, basis, sizes = fourier_space(stop[lost], -x.reshape(19,800)@stop)
    x[ii,missing] = root.reshape(n,80)
    B = basis.reshape(n,80,-1)
    m = B.shape[-1]
    h = basis.transpose(0,2,1) @ (P@B).reshape(19,320,m)
    h += np.eye(m)*1e-6
    b = base+(P@x[ii,missing,None])[...,0]
    coef = np.linalg.solve(h,basis.transpose(0,2,1)@b.reshape(19,320,1))
    x[ii,missing] -= (basis@coef).reshape(n,80)
    # Each lead has Fourier coordinates and four pairs of calibration unknowns.
    T = np.zeros((n,82,m+8),'f')
    T[:,:80,:m] = B
    T[:,80:,m:] = np.tile(np.eye(8,dtype='f').reshape(4,2,8),(19,1,1))
    theta = np.zeros((n,2),dtype='f')
    transfer = np.stack([mat[missing].transpose(0,2,1) for mat in (filt,speed,load)])
    prior = np.array([25.,90.],dtype='f')
    center = np.array([0.,.065],dtype='f')
    phase = np.outer(np.arange(200),np.arange(7,15))*(2*np.pi/200)
    waves = np.column_stack((np.cos(phase),np.sin(phase))).astype('f')/10
    drive = getattr(model,'_drive',np.zeros((n,1)))
    gain = (.55 + drive).astype('f')
    fine_counts = [4,8,12]
    frame = np.concatenate([p.y[...,:k].reshape(n,-1,4) for p,k in zip(packets,fine_counts)],1)
    # Competing read pointers scored only on the nine intact packets.
    orders = (np.arange(11)[:,None]+np.arange(11))%11
    for cutoff in [.05,.035,.024,.016,.011,.007,.004,.002,.001,.0004,.00015,.00006,0,0,0,0]:
        nuisance = np.stack((x@speed,x@load),axis=-1)
        v = x@filt+(nuisance@theta[:,:,None])[...,0]
        common = v.reshape(19,4,200).mean(0)@waves@waves.T
        sat = np.tile(np.tanh(common/.8),(19,1))
        ref = .68*sat
        raw = v-(.9+theta[:,1:])*ref-template.astype('f')
        filtered = np.arcsinh(gain*raw)/gain
        coupled = cutoff <= .0004
        width = 98 if coupled else 82
        projection = np.empty((n,200,width),dtype='f')
        projection[:,:,:80] = transfer[0]+sum(theta[:,k,None,None]*transfer[k+1] for k in range(2))
        projection[:,:,80:82] = nuisance
        # Map local increments to the common-mode Fourier drive BEFORE cancellation.
        if coupled:
            link = (waves.T@projection[:,:,:82]) @ T
        projection[:,:,81] -= ref
        if coupled:
            projection[:,:,82:] = (-.85*(.9+theta[:,1:])*(1-sat**2))[:,:,None]*waves
        projection /= np.sqrt(1+(gain*raw)**2)[:,:,None]
        A = np.zeros((n,width,width),dtype='f')
        A[:,:80,:80] = P
        A[:,80:82,80:82] = np.diag(prior)
        b = np.zeros((n,width),dtype='f')
        b[:,:80] = base+(P@x[ii,missing,None])[...,0]
        b[:,80:82] = (theta-center)*prior
        linear = [packet.linear(filtered) for packet in packets]
        pred = np.concatenate([r[:,:k].reshape(n,-1,4) for (r,j),k in zip(linear,fine_counts)],1)
        if cutoff >= .004:
            dist = ((pred[:,None,:,:]-frame[:,orders])**2).mean(-1)
            shift = np.argmin(np.partition(dist,8,axis=-1)[:,:,:9].sum(-1),axis=1)
            aligned = frame[ii,orders[shift]]
        values = ((pred-aligned)**2).mean(-1)
        healthy = values < np.partition(values,-2,axis=1)[:,[-2]]
        slots = [slice(0,4),slice(4,8),slice(8,11)]
        for packet,(r,j),k,sl in zip(packets,linear,fine_counts,slots):
            r -= packet.y.reshape(r.shape)
            r[:,:k] = (pred[:,sl]-aligned[:,sl]).reshape(-1,k)
            group = (r.reshape(len(r),-1,4)**2).mean(-1)
            noise = np.maximum(packet.sd[::4].astype("f"),cutoff/3)
            weight = 1/(noise**2+group/9)
            if cutoff <= .001:
                weight[:,:k//4] = healthy[:,sl].reshape(len(r),-1)/noise[:k//4]**2
                weight[:,k//4:] = np.where(group[:,k//4:] < 9*noise[k//4:]**2,1/noise[k//4:]**2,0)
            j = (j@projection.reshape(-1,packet.p,width)).reshape(n,-1,width)
            jt = (j*np.repeat(weight,4,axis=1).reshape(n,-1,1)).transpose(0,2,1)
            A += jt@j
            b += (jt@r.reshape(n,-1,1))[...,0]

        # Local normal equations with shared reference perturbation and
        # multiplier for the 64 consistency equations. Eliminate each lead.
        L = T.transpose(0,2,1)
        H = (L@(A[:,:82,:82]@T)).reshape(19,4,m+8,m+8).sum(1,dtype='d')
        H[:,np.arange(m),np.arange(m)] += (np.arange(m)>=sizes[:,None])
        g = (L@b[:,:82,None]).reshape(19,4,m+8,1).sum(1,dtype='d')
        if coupled:
            C = (A[:,82:,:82]@T).reshape(19,64,m+8).astype('d')
            D = link.reshape(19,64,m+8).astype('d')/19
            J = np.concatenate([C,D],axis=1)
            u = (B.transpose(0,2,1)@x[ii,missing,None]).reshape(19,4,m,1).sum(1,dtype='d')
            u = np.pad(u,((0,0),(0,8),(0,0)))
            ans = np.linalg.solve(H,np.concatenate((g,J.transpose(0,2,1),u),axis=2))
            z, normal = ans[:,:,:-1],ans[:,:,[-1]]
            if cutoff <= .001:
                err = (np.square(x.reshape(19,800).astype('d')).sum(1)-800)*.5
                defect = u.transpose(0,2,1)@z
                defect[:,0,0] -= err
                z -= normal@(defect/(u.transpose(0,2,1)@normal))
            border = np.zeros((128,128))
            border[:64,64:] = border[64:,:64] = -np.eye(64)
            idx = np.arange(64).reshape(4,16)
            border[idx[:,:,None],idx[:,None,:]] = A[:,82:,82:].reshape(19,4,16,16).sum(0,dtype='d')
            rhs = np.zeros(128)
            rhs[:64] = b[:,82:].reshape(19,64).sum(0,dtype='d')
            schur = (J@z).sum(0)
            correction = np.linalg.solve(border-schur[:,1:],rhs-schur[:,0])
            delta = z[:,:,0]-(z[:,:,1:]@correction)
        else:
            u = (B.transpose(0,2,1)@x[ii,missing,None]).reshape(19,4,m,1).sum(1,dtype='d')
            u = np.pad(u,((0,0),(0,8),(0,0)))
            delta,normal = np.linalg.solve(H,np.concatenate((g,u),axis=2)).transpose(2,0,1)
            if cutoff <= .001:
                err = (np.square(x.reshape(19,800).astype('d')).sum(1)-800)*.5
                dot = lambda v: (u[...,0]*v).sum(1)
                delta += normal*((err-dot(delta))/dot(normal))[:,None]
        step = .78 if cutoff > .004 else 1.
        theta -= step*delta[:,m:].reshape(n,2)
        theta[:] = np.clip(theta,[-.2,0],[.2,.175])
        x[ii,missing] -= step*(basis@delta[:,:m,None]).reshape(n,80)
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
    x64 = ref.reshape(n,200)
    power = (x64@filt + theta[:,:1]*(x64@speed) + theta[:,1:]*(x64@load))**2
    model._drive = .70*drive+.30*(power/(1+power)).mean(1,keepdims=True)
    return result
