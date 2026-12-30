#!/bin/bash
set -euo pipefail
cd /workspace
sed -i 's/return x_fused, out/return x_temporal, attn_weights.squeeze(-1), out/' decoder.py
sed -i '/^def recover(/,$d' alignment.py
cat >> alignment.py <<'PY'
from scipy.ndimage import uniform_filter1d

sites = np.array([(i,j) for i in range(3) for j in range(7) if (i,j)!=(0,3)])
a,b = np.where(np.triu(np.sum(abs(sites[:,None]-sites),2)==1))
E = np.eye(20)[a]-np.eye(20)[b]
tags = (np.arange(1024)%512 < 128)*9*np.sin(2*np.pi*(76+2*np.arange(20)[:,None])*np.arange(1024)/256)
f = np.arange(513)/4
# Broadband source density in the orthonormal Fourier coordinates.
background = 2100/np.maximum(f,4)
band = (f>=4)&(f<=40)


def project(x, filt=band):
    return np.fft.irfft(np.fft.rfft(x)*filt)


def lag(x):
    y = x.copy()
    y[...,0] = 0
    y[...,1:] = x[...,:-1]
    return y-x


def detector(v, start, basis):
    # Gain divided by the base. The columns of response carry changes
    # in block power through the detector memory to each sample.
    power = (v.reshape(20,8,128)**2).mean(2)
    decay = .42**np.arange(9)
    response = np.triu(.58 * .42**(np.arange(9)-np.arange(1,9)[:,None]),1) @ basis
    ratio = 1/(1+power/36)
    curve = start*(decay@basis) + (.60+.69*ratio)@response
    slope = -(.69*2/(36*128))*ratio**2
    end = start + 0.
    for target in (.60+.69*ratio).T:
        end = .42*end+.58*target[:,None]
    return curve,end,response,slope


def correct_pulses(residual, valid):
    # Compare the improvement from a code spike to that from a complete
    # settling response. Refit overlaps on the remaining innovation.
    pulse = 8*np.exp(-np.arange(18)/10)
    correction = np.zeros_like(residual)
    for row, mask, out in zip(residual, valid, correction):
        r = row*mask
        energy = np.correlate(mask, pulse**2)
        for _ in range(24):
            corr = np.correlate(r, pulse)
            gain = 2*abs(corr)-energy
            k = gain.argmax()
            n = abs(r).argmax()
            spike = 28*abs(r[n])-196
            if max(gain[k], spike) < 28:
                break
            if spike > gain[k]:
                out[n] += np.sign(r[n])*14
            else:
                out[k:k+18] += np.sign(corr[k])*pulse
            r = (row-out)*mask
    return correction


class Stream:
    def __init__(self):
        self.n = 0
        self.R = np.zeros((20,20))

    def step(self, packet):
        x,g = self.recover(**packet)
        self.R = EA_online(x,self.R,self.n)
        self.n += 1
        d,q = np.linalg.eigh(self.R+np.eye(20))
        return x,g,((q/np.sqrt(d))@q.T)@x

    def recover(self, y, valid, modes, pilot, aux, basis, sigma):
        probe = pilot.any()
        if probe:
            self.h = np.full(len(E), .16)
            self.d = np.full((20,1), .22)
            self.b = np.ones((20,1))
            self.level = np.ones((20,1))
            self.last = np.zeros((20,1))
        injection = pilot+tags if probe else 0.
        pickup = (aux[:,None]*basis).reshape(18,-1)
        c = np.zeros((20,18))
        s = np.zeros((8,1024))
        for j,width in enumerate([9,5,2.5,1.4,.85,.5,.32,.20,.10,0,0,0,0]):
            transfer = np.linalg.inv(np.eye(20)+(E.T*self.h)@E)
            L = transfer@modes
            raw = L@s + transfer@injection if probe else L@s
            diff = lag(raw)
            diff[:,0] += self.last[:,0]
            v = raw+self.d*diff+c@pickup
            factor,_,response,slope = detector(v,self.level,basis)
            g = self.b*factor
            residual = y-g*v
            if j in (6, 9, 11):
                faults = correct_pulses(residual, valid)
            if j >= 6:
                residual -= faults
            # Between drives, uncertainty in the fitted electronics adds
            # a signal-dependent component to the measurement error.
            variance = sigma**2 + width**2
            if not probe:
                variance = variance + (.009*raw)**2 + (.014*diff)**2
            r2 = residual**2/variance
            w = valid/variance
            if j<5:
                w /= 1+r2/7
            else:
                def smooth(x):
                    return uniform_filter1d(x,11,axis=1,mode="nearest")
                group = smooth(valid*np.minimum(r2,64))/np.maximum(smooth(valid*1.),.25)
                w /= (1+(r2/14)**2)*(1+(group/6)**3)

            # Derivative of the AGC including all subsequent blocks.
            kernel = slope[:,:,None]*v.reshape(20,8,128)
            gv = self.b*v
            def tangent(x):
                return g*x + gv*(np.sum(kernel*x.reshape(20,8,128),2)@response)
            def adjoint(x):
                tail = (x*gv)@response.T
                return g*x + (tail[:,:,None]*kernel).reshape(20,1024)
            def columns(x):
                tail = np.einsum('cbt,ckbt->ckb',kernel,x.reshape(20,-1,8,128))
                return g[:,None]*x + gv[:,None]*(tail@response)

            local = np.broadcast_to(pickup,(20,*pickup.shape))
            prior = np.full(18,21.)
            delta = c
            if probe:
                D = columns(np.concatenate((local,diff[:,None]),axis=1))
                D = np.concatenate((D,(v*factor)[:,None]),axis=1)
                prior = np.r_[prior,70.,65.]
                delta = np.column_stack((c,self.d-.22,self.b-1.))
            else:
                D = columns(local)
            dw = D*w[:,None]
            inv = np.linalg.inv(dw@D.transpose(0,2,1)+np.diag(prior))
            P = inv@dw
            bias = (inv@(prior*delta)[...,None])[...,0]
            def fit(x):
                return (P@x[...,None])[...,0]
            def render(q):
                return (q[:,None]@D)[:,0]
            def remove(x):
                return x-render(fit(x))

            if probe:
                # d transfer = -transfer d(Laplacian) transfer.
                dr = -(transfer@E.T)[:,:,None]*(E@raw)
                H = columns(dr+self.d[:,None]*lag(dr))
                reduced = H-(H@P.transpose(0,2,1))@D
                HT = (H*w[:,None]).transpose(1,0,2).reshape(len(E),-1)
                U = reduced.transpose(1,0,2).reshape(len(E),-1)
                edge_inv = np.linalg.inv(HT@U.T+np.eye(len(E))*16)
                def edgefit(x):
                    return edge_inv@(HT@x.ravel())
                def eliminate(x):
                    v0 = remove(x)
                    return v0-(edgefit(v0)@U).reshape(y.shape)
            else:
                eliminate = remove

            def forward(q):
                field = L@q
                return tangent(field+self.d*lag(field))
            def back(x):
                u = adjoint(w*x)
                out = (1-self.d)*u
                out[:,:-1] += self.d*u[:,1:]
                return project(L.T@out)

            rhs = residual-render(fit(residual)-bias)
            if probe:
                dh = edgefit(rhs)-edge_inv@(16*(self.h-.15))
                rhs -= (dh@U).reshape(y.shape)
            # Pool the modal periodogram, keeping narrow peaks local to
            # their measured bins. Avoid fitting the early artifact residual.
            power = background
            if j >= 6:
                spectrum = np.fft.rfft(s, norm="ortho")
                energy = np.mean(abs(spectrum)**2, axis=0)
                power = .65*background + .35*energy
            rhs = back(rhs)-project(s,band/power)
            def normal(q):
                return back(eliminate(forward(q)))+project(q,band/power)
            gram = (L.T*(w*g*g).mean(1))@L
            eig,rot = np.linalg.eigh(gram)
            filt = band/(eig[:,None]+1/power)
            def condition(r):
                return rot@project(rot.T@r,filt)

            update = np.zeros_like(s)
            r = rhs
            direction = condition(r)
            dot = (r*direction).sum()
            tol = max(dot*1e-8,1e-17)
            for _ in range(12 if j<6 else (24 if j<10 else 44)):
                if dot <= tol:
                    break
                z = normal(direction)
                scale = dot/(direction*z).sum()
                update += scale*direction
                r -= scale*z
                z = condition(r)
                nxt = (r*z).sum()
                direction = z+(nxt/dot)*direction
                dot = nxt
            s = project(s+update)
            rest = residual-forward(update)
            if probe:
                dh -= edgefit(remove(forward(update)))
                rest -= np.einsum('cek,e->ck',H,dh)
                self.h = (self.h+dh).clip(0,.62)
            dc = fit(rest)-bias
            c += dc[:,:18]
            if probe:
                self.d = (self.d+dc[:,18:19]).clip(.03,.42)
                self.b = (self.b+dc[:,19:]).clip(.82,1.23)

        x = modes@s
        raw = np.linalg.solve(np.eye(20)+(E.T*self.h)@E,x+injection)
        diff = lag(raw)
        diff[:,0] += self.last[:,0]
        self.last = raw[:,-1:].copy()
        factor,self.level,_,_ = detector(raw+self.d*diff+c@pickup,self.level,basis)
        return x,self.b*factor
PY
