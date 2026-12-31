"""Research-only capillary simulator. Adapted under CC BY-NC-SA 4.0, see LICENSE."""
import numpy as np

def ComputeResModHagPois(piperad,pipelen,mu):
    # Check viscosity
    if(not np.isscalar(mu)):
        raise RuntimeError('The viscosity must be a scalar > 0')
    if(mu<=0):
        raise RuntimeError('The viscosity must be a scalar > 0')

    # Compute resistance for a scalar
    if(np.isscalar(piperad) or np.isscalar(pipelen)):

        if( (np.isscalar(piperad) and np.isscalar(pipelen)) != (np.isscalar(piperad) or np.isscalar(pipelen))  ):
            raise RuntimeError('If you are trying to compute a scalar resistance, then both radius and length must be scalars.')

        # Get geometric characteristics of the current pipe
        pipedim = 2.0*piperad       # pipe diameter in mm
        rad_um = 1000.0*piperad     # pipe radius in um

        zmat = 4.0*(1.0 - 0.863*np.exp(-rad_um/14.3) + 27.5*np.exp(-rad_um/0.351))*( (128.0*mu*pipelen)/(pipedim*pipedim*pipedim*pipedim*np.pi) )    # Resistance expressed in mPa x s/mm3

    # Compute resistance for a network
    else:

        if(piperad.shape[0]!=piperad.shape[1]):
            raise RuntimeError('ERROR. The radius matrix R must be squared.')
        if(pipelen.shape[0]!=pipelen.shape[1]):
            raise RuntimeError('ERROR. The pipe length matrix L must be squared.')
        if(pipelen.shape[0]!=piperad.shape[0]):
            raise RuntimeError('ERROR. The pipe length matrix L and the radius matrix L must have the same size.')

        # Total number of nodes
        Nnodes = piperad.shape[0]       # Total number of nodes

        # Allocate matrix of flow resistances
        zmat = np.zeros((Nnodes,Nnodes)) + np.nan

        # Calculate resistances
        for ii in range(0,Nnodes):
            for jj in range(ii+1,Nnodes):

                # Get geometric characteristics of the current pipe
                radij = piperad[ii,jj]      # pipe radius in mm
                dimij = 2.0*radij           # pipe diameter in mm
                radij_um = 1000.0*radij     # pipe radius in um
                lenij = pipelen[ii,jj]      # pipe length in mm

                zij = 4.0*(1.0 - 0.863*np.exp(-radij_um/14.3) + 27.5*np.exp(-radij_um/0.351))*( (128.0*mu*lenij)/(dimij*dimij*dimij*dimij*np.pi) )   # Resistance expressed in mPa x s/mm3

                # Store resistance to flow of the current pipe
                zmat[ii,jj] = zij
                zmat[jj,ii] = zij


    return zmat



def Traj2Signal(spinpos,gradx,grady,gradz,deltatime):
    # Check that everything makes sense
    if(spinpos.ndim!=3):
        raise RuntimeError('ERROR. The spin trajectories must be stored as a 3D numpy array of size 3 x number_of_time_points x number_of_spins')
    if(spinpos.shape[0]!=3):
        raise RuntimeError('ERROR. The 0-th dimension of the spin trajectories spinpos must be 3, i.e., spinpos.shape[0] must be 3')
    if( (gradx.ndim!=1) or (grady.ndim!=1) or (gradz.ndim!=1) ):
        raise RuntimeError('ERROR. Each of gx(t), gy(t), gz(t) must be a 1D array')
    if( (gradx.size!=grady.size) or (gradx.size!=gradz.size)  ):
        raise RuntimeError('ERROR. gx, gy and gz do not agree in size')
    if( gradx.size!=spinpos.shape[1] ):
        raise RuntimeError('ERROR. The duration of the gradient waveform does not match the temporal duration of the spin trajectories')
    if( not np.isscalar(deltatime) ):
        raise RuntimeError('ERROR. The sampling period deltatime must be a scalar > 0 expressed in [s]')
    if(deltatime<=0.0):
        raise RuntimeError('ERROR. The sampling period deltatime must be a scalar > 0 expressed in [s]')

    # Get phase of all molecules
    Nspins = spinpos.shape[2]
    spinphase = np.zeros(Nspins)
    spinsig = np.zeros(Nspins) + 1j*np.zeros(Nspins)
    gammaproton = 267.522187*1e6                            # Proton gyromagnetic ratio in 1/(s x T)
    for kk in range(0,Nspins):

        # Get x(t), y(t), z(t) for current spin
        xt = spinpos[0,:,kk]
        yt = spinpos[1,:,kk]
        zt = spinpos[2,:,kk]


        phaseacc = -1.0*gammaproton*deltatime*np.sum( gradx*xt + grady*yt + gradz*zt )
        spinsig[kk] = np.exp(1j*phaseacc)          # Complex-valued signal of the kk-th spin
        spinphase[kk] = phaseacc


    sig = np.mean(spinsig)
    mag = np.sqrt( np.real(sig)*np.real(sig) + np.imag(sig)*np.imag(sig) )
    phase = np.angle(sig)


    return mag, phase, spinphase



def getGradPGSE(bval, Gdur, Gsep, Gdir, dt, Nsample=None):
    # Make sure inputs make sense
    if( not np.isscalar(bval) ):
        raise RuntimeError('ERROR. The b-value must be a scalar (units: s/mm2), but you passed {} s/mm2'.format(bval))
    if( not np.isscalar(Gdur) ):
        raise RuntimeError('ERROR. The gradient duration must be a scalar (units: s), but you passed {} s'.format(Gdur))
    if( not np.isscalar(Gsep) ):
        raise RuntimeError('ERROR. The gradient separation must be a scalar (units: s), but you passed {} s'.format(Gsep))
    if(bval<0):
        raise RuntimeError('ERROR. A negative b-value does not make sense, but you passed {} s/mm2'.format(bval))
    if(Gdur<0):
        raise RuntimeError('ERROR. A negative gradient duration does not make sense, but you passed {} s'.format(bval))
    if(Gsep<0):
        raise RuntimeError('ERROR. A negative gradient separation does not make sense, but you passed {} s'.format(bval))
    if(Gsep<Gdur):
        raise RuntimeError('ERROR. The gradient separation cannot be shorter than the duration - you passed a duration of {} and a separation of {} s'.format(Gdur,Gsep))
    if( (Gdir.ndim!=1) or (Gdir.size!=3) ):
        raise RuntimeError('ERROR. The gradient direction must be a 1D numpy array of size 3, but you passed {}'.format(Gdir))
    if( not np.isscalar(dt) ):
        raise RuntimeError('ERROR. The sampling period must be a scalar expressed in s')
    if(dt<0.0):
        raise RuntimeError('ERROR. The sampling period must be a number > 0 expressed in s')


    # Gradient strength in T/mm
    gammar = 267.522187*1e6                      # Proton gyromagnetic ratio in 1/(s x T)

    # Deal with a b = 0.0 measurement
    if( (bval==0.0) or (Gdur==0.0) or (Gsep==0.0) or (np.linalg.norm(Gdir)==0.0) ):

        if(Nsample is not None):
            grx = np.zeros(Nsample)
            gry = np.zeros(Nsample)
            grz = np.zeros(Nsample)
            timearr = dt*np.linspace(0,float(Nsample)-1,Nsample)    # Time array (units: s)
        else:
            raise RuntimeError('ERROR. For a b = 0 measurement, the number of time points of the gradient waveform Nsample cannot be None')

    # Deal with a DW measurement
    else:

        # Get the required gradient strength
        Gval = np.sqrt( bval / ( gammar*gammar * Gdur*Gdur * (Gsep - Gdur/3.0) ) )

        # Make sure the gradient direction has unit norm
        gn = Gdir/np.linalg.norm(Gdir)


        Nt_dur = int(np.round(Gdur/dt) + 1)
        Nt_sep = int(np.round(Gsep/dt) + 1)
        if(Nt_sep<=Nt_dur):
            Nt_sep = Nt_dur + 1
        Gpos = Gval*np.ones(Nt_dur)
        Gbuffer = np.zeros(Nt_sep)
        Gbuffer[0:Nt_dur] = Gpos
        Gtime = np.concatenate((Gbuffer,-1.0*Gpos))
        Ntpoints_initial = Gtime.size                             # Number of time points required for the simulation


        if(Nsample is not None):
            if(Ntpoints_initial>=Nsample):
                Ntpoints_final = Ntpoints_initial
            else:
                Nmissing = Nsample - Ntpoints_initial
                Gtime = np.concatenate((Gtime,np.zeros(Nmissing)))
                Ntpoints_final = Gtime.size
        else:
            Ntpoints_final = Ntpoints_initial

        # Get final time array
        timearr = dt*np.linspace(0,float(Ntpoints_final)-1,Ntpoints_final)    # Time array (units: s)

        # Get time-dependent components Gx(t), Gy(t), Gz(t)
        grx = Gtime*gn[0]
        gry = Gtime*gn[1]
        grz = Gtime*gn[2]

    # Return Gx(t), Gy(t), Gz(t) and time array
    return grx, gry, grz, timearr




def ComputeFlow(radmat, resmat, nodein, nodeout, qin, solver):
    g = np.nan_to_num(1.0 / resmat)
    lap = np.diag(g.sum(1)) - g
    free = np.arange(len(g)) != nodeout
    p = np.zeros(len(g))
    p[free] = np.linalg.solve(lap[free][:,free], qin*(np.arange(len(g))[free] == nodein))
    flow = g * (p[:,None] - p)
    target = np.zeros(len(g))
    target[[nodein,nodeout]] = qin, -qin
    if np.max(abs(flow.sum(1)-target)) > qin*1e-8:
        raise ArithmeticError("unbalanced network")
    np.fill_diagonal(flow, np.nan)
    return flow


class pipenet:
    def __init__(self,nodes,radii,qin,idxin,idxout,radiusin=None,visc=1.20,flowmodel='blood',solver='numerical'):
        # Check for consistency of input parameters
        if( nodes.shape[0]!=3):
            raise RuntimeError('ERROR. The matrix of nodes must have size 3 x number of nodes.')
        Nnodes = nodes.shape[1]

        if( (radii.shape[0]!=radii.shape[1]) or (radii.shape[0]!=Nnodes) ):
            raise RuntimeError('ERROR. The size of the matrix of pipe radii does not match the number of nodes.')

        for ii in range(0,Nnodes):
            radii[ii,ii] = np.nan

        if( (idxin > (Nnodes-1)) or (idxout > (Nnodes-1)) or (idxin < 0) or (idxout < 0) ):
            raise RuntimeError('ERROR. Invalid index of the input and/or output output nodes.')


        # Calculate matrix of pipe lengths
        lengths = np.zeros((Nnodes,Nnodes))
        for ii in range(0,Nnodes):
            for jj in range(0,Nnodes):
                if np.isfinite(radii[ii,jj]):
                    lengths[ii,jj] = np.sqrt( (nodes[0,ii] - nodes[0,jj])**2 + (nodes[1,ii] - nodes[1,jj])**2 + (nodes[2,ii] - nodes[2,jj])**2 )
        for ii in range(0,Nnodes):
            lengths[ii,ii] = np.nan

        # Store vascular network parameters
        self.flowmodel = flowmodel            # Hemodynamics model
        self.nodepos = np.copy(nodes)
        self.totnodes = Nnodes                # Number of nodes in the vascular network
        self.radmat = np.copy(radii)
        self.nodein = idxin                   # Index of input node
        self.nodeout = idxout                 # Index of output node
        self.visco = visc
        self.qin = qin                        # Input volumetric flow rate in mm3/s
        self.lengthmat = np.copy(lengths)
        self.solver= solver                   # Computation package

        if(radiusin is None):
            nonzero_count =np.count_nonzero(~np.isnan(self.radmat[self.nodein, :]) & (self.radmat[self.nodein, :] != 0))
            radius_sum = np.nansum(self.radmat[self.nodein,:])
            radiusin = radius_sum / nonzero_count
        self.radiusin = radiusin
        if(self.flowmodel=='blood'):

            # Resistances in mPa x s/mm3
            resmat = ComputeResModHagPois(self.radmat, self.lengthmat, self.visco)
            self.resmat = np.copy(resmat)

            # Volumetric flow in mm3/s
            flowmat = ComputeFlow(self.radmat, self.resmat, self.nodein, self.nodeout, self.qin,self.solver)
            self.flowmat = np.copy(flowmat)

            # Velocities in mm/s
            areas = np.pi*self.radmat*self.radmat
            velmat = flowmat/areas
            self.velmat = np.copy(velmat)

        else:
            raise RuntimeError('ERROR. The flow model {} does not exist - use blood'.format(self.flowmodel))


        connmat = np.copy(self.flowmat)  # Connectivity matrix
        connmat[connmat>0] = 1
        connmat[connmat<0] = -1
        self.connmat = np.copy(connmat)

    def calcMicroPar(self):
        connectivity = np.abs(self.connmat) # connectivity matrix storing node connections

        v = np.abs(self.velmat)
        varray = v[connectivity==1]
        vm = np.mean(varray)                # mean velocity  (mm/s)
        vs = np.std(varray)                 # standard deviation of velocity  (mm/s)
        return vm, vs

    def GetTrajUniformSeed(self, Ntpoints, Nspins, dt, seednumber):
        """Volume-stratified spins, exact crossings, periodic continuation."""
        rng = np.random.default_rng(seednumber)
        Vmat = 1000.0**3*np.pi*self.lengthmat*self.radmat*self.radmat
        Vmat[np.isnan(Vmat)] = 0.0
        start, end = np.where(self.connmat > 0)
        volume = Vmat[start,end]
        edges = np.searchsorted(np.cumsum(volume),
            volume.sum()*(np.arange(Nspins)+rng.random(Nspins))/Nspins)
        flow = np.maximum(0, np.nan_to_num(self.flowmat))
        total = flow.sum(axis=1, keepdims=True)
        cdf = np.cumsum(flow / np.where(total>0,total,1),axis=1)
        cdf[:,-1] = 1
        lookup = np.full_like(flow, -1, dtype=int)
        lookup[start,end] = np.arange(len(start))
        xyz = self.nodepos.T
        step = xyz[end]-xyz[start]
        duration = self.lengthmat[start,end] / self.velmat[start,end]
        offset = np.zeros((Nspins,3))
        advance = xyz[self.nodeout] - xyz[self.nodein]
        age = rng.random(Nspins)*duration[edges]
        rmat = np.empty((3,Ntpoints,Nspins))
        visits = Nspins
        for t in range(Ntpoints):
            while (hit := np.flatnonzero(age >= duration[edges])).size:
                visits += hit.size
                age[hit] -= duration[edges[hit]]
                node = end[edges[hit]]
                wrap = node == self.nodeout
                offset[hit[wrap]] += advance
                node[wrap] = self.nodein
                dest = (rng.random((hit.size,1)) >= cdf[node]).sum(1)
                edges[hit] = lookup[node,dest]
                if (edges[hit]<0).any():
                    raise ArithmeticError("invalid transition")
            rmat[:,t] = (offset + xyz[start[edges]] +
                         step[edges]*(age/duration[edges])[:,None]).T
            age += dt
        return rmat, visits/Nspins

    # BEGIN EXTENSION
    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        phase = -gamma * float(dt) * np.einsum("acl,cls->as", gradients, walk, optimize=True)
        sig = np.mean(np.exp(1j * phase), axis=1)
        return np.abs(sig).astype(np.float64)

    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        f, d, w, gain = _b_ref_reconstruct(y, b, x, sigma, spectra, properties)
        V, T, N, K = w.shape
        w_disc = np.zeros_like(w)
        p_vn = w.sum(axis=3).mean(axis=1)
        p_vn /= p_vn.sum(axis=1, keepdims=True)
        k_grid = np.arange(K, dtype=float)
        u_hat = np.sum(w * k_grid[None, None, None, :], axis=3) / np.maximum(w.sum(axis=3), 1e-12)
        k_near = np.clip(np.rint(u_hat).astype(int), 0, K - 1)
        w_disc[np.arange(V)[:, None, None], np.arange(T)[None, :, None], np.arange(N)[None, None, :], k_near] = p_vn[:, None, :]
        return f, d, w_disc, gain


def _b_schur_step_1d(r, w_wt, x, sigma, thresh_mult=26.0):
    V = len(r)
    W0 = float(np.sum(w_wt))
    if W0 < 1e-8:
        return 0, 0, 0.0
    wx = w_wt * x
    W1 = float(np.sum(wx))
    W2 = float(np.sum(wx * x))
    wr = w_wt * r
    R0 = float(np.sum(wr))
    R1 = float(np.sum(wr * x))
    det = max(W0 * W2 - W1 * W1, 1e-12)
    i00, i01, i11 = W2 / det, -W1 / det, W0 / det
    u0 = i00 * R0 + i01 * R1
    u1 = i01 * R0 + i11 * R1
    res = r - u0 - u1 * x
    P_w = np.concatenate([[0.0], np.cumsum(w_wt)])
    P_wx = np.concatenate([[0.0], np.cumsum(wx)])
    P_wres = np.concatenate([[0.0], np.cumsum(w_wt * res)])
    idx = np.arange(0, V + 1, 4)
    if idx[-1] != V:
        idx = np.append(idx, V)
    I0 = P_w[idx][None, :] - P_w[idx][:, None]
    I1 = P_wx[idx][None, :] - P_wx[idx][:, None]
    Ir = P_wres[idx][None, :] - P_wres[idx][:, None]
    den = I0 - (i00 * I0 * I0 + 2.0 * i01 * I0 * I1 + i11 * I1 * I1)
    span = idx[None, :] - idx[:, None]
    valid = (span >= 12) & (span <= V - 12) & (den > 1e-6 * W0)
    score = np.where(valid, (Ir * Ir) / np.maximum(den, 1e-12), 0.0)
    fb = int(np.argmax(score))
    bi, bj = divmod(fb, len(idx))
    thresh = thresh_mult * (sigma * sigma)
    if score[bi, bj] < thresh:
        return 0, 0, 0.0
    ls = np.arange(max(0, idx[bi] - 4), min(V - 12, idx[bi] + 4) + 1)
    es = np.arange(max(12, idx[bj] - 4), min(V, idx[bj] + 4) + 1)
    I0r = P_w[es][None, :] - P_w[ls][:, None]
    I1r = P_wx[es][None, :] - P_wx[ls][:, None]
    Irr = P_wres[es][None, :] - P_wres[ls][:, None]
    den_r = I0r - (i00 * I0r * I0r + 2.0 * i01 * I0r * I1r + i11 * I1r * I1r)
    span_r = es[None, :] - ls[:, None]
    val_r = (span_r >= 12) & (span_r <= V - 12) & (den_r > 1e-6 * W0)
    sc_r = np.where(val_r, (Irr * Irr) / np.maximum(den_r, 1e-12), 0.0)
    fbr = int(np.argmax(sc_r))
    ri, rj = divmod(fbr, len(es))
    if sc_r[ri, rj] < thresh:
        return 0, 0, 0.0
    return int(ls[ri]), int(es[rj]), float(Irr[ri, rj] / den_r[ri, rj])


def _b_local_spike_mask(r, s_col, obs_col, sigma):
    V = len(r)
    good = obs_col.copy()
    idx_obs = np.flatnonzero(good)
    if idx_obs.size < 10:
        return good
    r_fill = np.interp(np.arange(V), idx_obs, r[idx_obs])
    pad = np.pad(r_fill, 3, mode="edge")
    med7 = np.median(np.stack([pad[k:k + V] for k in range(7)], axis=0), axis=0)
    resid = np.abs(r - med7) * s_col
    good &= resid < max(4.2 * sigma, 0.020)
    return good


def _b_fit_gain_joint(y, s, x, sigma, use_model_resid=False, prev_gain=None):
    V, T, M = y.shape
    obs = np.isfinite(y)
    s_safe = np.maximum(s, 1e-6)
    s2 = s * s
    r_all = np.where(obs, y / s_safe - 1.0, 0.0)
    W = np.zeros((V, T, M), dtype=float)
    if use_model_resid and prev_gain is not None:
        res = np.where(obs, y - prev_gain * s, 0.0)
        u = np.abs(res) / (3.0 * max(sigma, 1e-4))
        rob = np.where(u < 1.2, 1.0, np.where(u < 2.8, (1.0 - ((u - 1.2) / 1.6) ** 2) ** 2, 0.0))
        W = np.where(obs, rob * s2, 0.0)
    else:
        for t in range(T):
            for m in range(M):
                ok = _b_local_spike_mask(r_all[:, t, m], s[:, t, m], obs[:, t, m], sigma)
                W[:, t, m] = np.where(ok, s2[:, t, m], 0.0)

    def solve_m(m, ivs, Wm):
        active_t = [t for t in range(T) if ivs[t][1] > ivs[t][0]]
        n_p = 2 * (T - 1) + len(active_t)
        H = np.zeros((n_p, n_p), dtype=float)
        g = np.zeros(n_p, dtype=float)
        tm1 = T - 1
        for t in range(T):
            wt = Wm[:, t]; rt = r_all[:, t, m]
            w0 = float(wt.sum()); w1 = float((wt * x).sum()); w2 = float((wt * x * x).sum())
            r0 = float((wt * rt).sum()); r1 = float((wt * rt * x).sum())
            if t < tm1:
                idx0, sgn0 = [t], [1.0]; idx1, sgn1 = [tm1 + t], [1.0]
            else:
                idx0, sgn0 = list(range(tm1)), [-1.0] * tm1
                idx1, sgn1 = list(range(tm1, 2 * tm1)), [-1.0] * tm1
            for ia, sa in zip(idx0, sgn0):
                g[ia] += sa * r0
                for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w0
                for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w1
            for ia, sa in zip(idx1, sgn1):
                g[ia] += sa * r1
                for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w1
                for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w2
            l_b, e_b = ivs[t]
            if e_b > l_b:
                ic = 2 * tm1 + active_t.index(t)
                ws = wt[l_b:e_b]; xs = x[l_b:e_b]; rs = rt[l_b:e_b]
                s0 = float(ws.sum()); s1 = float((ws * xs).sum()); sr = float((ws * rs).sum())
                H[ic, ic] += s0; g[ic] += sr
                for ia, sa in zip(idx0, sgn0): H[ia, ic] += sa * s0; H[ic, ia] += sa * s0
                for ia, sa in zip(idx1, sgn1): H[ia, ic] += sa * s1; H[ic, ia] += sa * s1
        H[np.diag_indices(n_p)] += 1e-10
        sol = np.linalg.solve(H, g)
        a0m = np.empty(T); a0m[:tm1] = sol[:tm1]; a0m[tm1] = -sol[:tm1].sum()
        a1m = np.empty(T); a1m[:tm1] = sol[tm1:2 * tm1]; a1m[tm1] = -sol[tm1:2 * tm1].sum()
        gm = 1.0 + a0m[None, :] + a1m[None, :] * x[:, None]
        for j, t in enumerate(active_t):
            l_b, e_b = ivs[t]
            gm[l_b:e_b, t] += sol[2 * tm1 + j]
        return gm

    gain = np.ones((V, T, M))
    for it in range(2):
        if it == 1:
            res = np.where(obs, y - gain * s, 0.0)
            u = np.abs(res) / (2.5 * max(sigma, 1e-4))
            rob = np.where(u < 1.3, 1.0, np.where(u < 2.8, (1.0 - ((u - 1.3) / 1.5) ** 2) ** 2, 0.0))
            W = np.where(obs, rob * s2, 0.0)
        for m in range(M):
            ivs = []
            for t in range(T):
                l_b, e_b, _ = _b_schur_step_1d(r_all[:, t, m], W[:, t, m], x, sigma, thresh_mult=26.0)
                ivs.append((l_b, e_b))
            gain[:, :, m] = solve_m(m, ivs, W[:, :, m])
    return np.clip(gain, 0.45, 1.55)


def _b_ref_reconstruct(y, b, x, sigma, spectra, properties):
    V, T, M = y.shape
    N, K, _A = spectra.shape
    is_b0 = b == 0.0
    is_vasc = (b > 0.0) & (b <= 100.0)
    is_hi = b > 100.0
    n_vasc = int(is_vasc.sum())
    b_hi = b[is_hi]
    b_vasc = b[is_vasc]
    S_obs = spectra[:, :, :n_vasc]
    obs = np.isfinite(y)
    gain = np.ones((V, T, M), dtype=float)
    if is_b0.any():
        gain[:, :, is_b0] = _b_fit_gain_joint(y[:, :, is_b0], np.ones((V, T, int(is_b0.sum()))), x, sigma)

    y_hi = y[:, :, is_hi]
    med_hi_t = np.nanmedian(y_hi, axis=1, keepdims=True)
    y_hi_clean = np.where(np.abs(y_hi - med_hi_t) < 0.35, y_hi, np.nan)
    with np.errstate(all="ignore"):
        mean_hi = np.nanmean(y_hi_clean, axis=1)
    mean_hi = np.where(np.isfinite(mean_hi), mean_hi, np.squeeze(med_hi_t, axis=1))
    d_grid = np.linspace(0.2, 3.0, 141)
    E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
    fin_hi = np.isfinite(mean_hi)
    m_hi_z = np.where(fin_hi, mean_hi, 0.0)
    num = np.einsum("vm,gm->vg", m_hi_z, E_grid)
    den = np.einsum("vm,gm->vg", fin_hi.astype(float), E_grid * E_grid)
    one_m_f = np.clip(num / np.maximum(den, 1e-12), 0.5, 1.0)
    pred_hi = one_m_f[:, :, None] * E_grid[None, :, :]
    err_hi = np.sum(np.where(fin_hi[:, None, :], (m_hi_z[:, None, :] - pred_hi) ** 2, 0.0), axis=2)
    best_g = np.argmin(err_hi, axis=1)
    d = d_grid[best_g].copy()
    f = np.clip(1.0 - one_m_f[np.arange(V), best_g], 0.01, 0.5)

    E_hi_init = (1.0 - f[:, None]) * np.exp(-d[:, None] * b_hi[None, :] / 1000.0)
    gain[:, :, is_hi] = _b_fit_gain_joint(
        y[:, :, is_hi], np.broadcast_to(E_hi_init[:, None, :], (V, T, int(is_hi.sum()))).copy(), x, sigma
    )
    y_vasc = y[:, :, is_vasc]
    with np.errstate(all="ignore"):
        med_v_t = np.nanmedian(y_vasc, axis=1, keepdims=True)
        y_v_clean = np.where(np.abs(y_vasc - med_v_t) < 0.35, y_vasc, np.nan)
        mean_v = np.nanmean(y_v_clean, axis=1)
    mean_v = np.where(np.isfinite(mean_v), np.maximum(mean_v, 0.1), 0.5)
    gain[:, :, is_vasc] = _b_fit_gain_joint(
        y_vasc, np.broadcast_to(mean_v[:, None, :], (V, T, n_vasc)).copy(), x, sigma * 2.5
    )

    S0 = S_obs[:, :-1, :]
    dS = S_obs[:, 1:, :] - S0
    th = 2.0 * np.pi * np.arange(T) / T
    H_hi = np.column_stack([np.cos(3 * th), np.sin(3 * th), np.cos(4 * th)])
    Q_hi, _ = np.linalg.qr(H_hi)
    P_hi = Q_hi @ Q_hi.T

    w = np.zeros((V, T, N, K), dtype=float)
    s_est = np.ones((V, T, M), dtype=float)
    n_alt = 5
    for alt in range(n_alt):
        if alt == 0:
            rob_w = obs.astype(float)
        else:
            res_all = np.where(obs, y - gain * s_est, 0.0)
            sc = max(sigma, 1e-4) * (3.2 if alt == 1 else 2.5)
            u_r = np.abs(res_all) / sc
            rob_w = np.where(obs, np.where(u_r < 1.5, 1.0, np.where(u_r < 3.2, (1.0 - ((u_r - 1.5) / 1.7) ** 2) ** 2, 0.0)), 0.0)
        W_eff = rob_w * (gain * gain)
        y_over_g = np.where(obs, y / np.maximum(gain, 0.45), 0.0)
        E_vasc = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
        z_vasc = y_over_g[:, :, is_vasc] - (1.0 - f[:, None, None]) * E_vasc[:, None, :]
        W_v = W_eff[:, :, is_vasc]

        cost_vn = np.zeros((V, N), dtype=float)
        u_vtn = np.zeros((V, T, N), dtype=float)
        for v0 in range(0, V, 64):
            v1 = min(V, v0 + 64)
            zv = z_vasc[v0:v1]; Wv = W_v[v0:v1]; Wz = Wv * zv
            Wz2 = np.sum(Wv * zv * zv, axis=2)
            Wz_S0 = np.einsum("ctm,nkm->ctnk", Wz, S0)
            Wz_dS = np.einsum("ctm,nkm->ctnk", Wz, dS)
            W_S0S0 = np.einsum("ctm,nkm->ctnk", Wv, S0 * S0)
            W_S0dS = np.einsum("ctm,nkm->ctnk", Wv, S0 * dS)
            W_dSdS = np.einsum("ctm,nkm->ctnk", Wv, dS * dS)
            fc = f[v0:v1, None, None, None]; fc2 = fc * fc
            al = np.clip((fc * Wz_dS - fc2 * W_S0dS) / np.maximum(fc2 * W_dSdS, 1e-15), 0.0, 1.0)
            loss_k = Wz2[:, :, None, None] - 2.0 * fc * (Wz_S0 + al * Wz_dS) + fc2 * (W_S0S0 + 2.0 * al * W_S0dS + al * al * W_dSdS)
            bk = np.argmin(loss_k, axis=3)
            ci = np.arange(v1 - v0)[:, None, None]; ti = np.arange(T)[None, :, None]; ni = np.arange(N)[None, None, :]
            cost_vn[v0:v1] = np.sum(loss_k[ci, ti, ni, bk], axis=1)
            u_vtn[v0:v1] = bk + al[ci, ti, ni, bk]

        logp = -(cost_vn - cost_vn.min(axis=1, keepdims=True)) / (2.0 * sigma * sigma)
        p_vn = np.exp(np.clip(logp, -60.0, 0.0))
        p_vn /= np.sum(p_vn, axis=1, keepdims=True)

        if alt == n_alt - 1:
            for v in range(V):
                top_ns = np.flatnonzero(p_vn[v] > 1e-4)
                for n in top_ns:
                    u_vec = u_vtn[v, :, n].copy()
                    k0v = np.minimum(np.floor(u_vec).astype(int), K - 2)
                    dS_cur = dS[n, k0v]
                    info_t = (f[v] ** 2) * np.sum(W_v[v] * dS_cur * dS_cur, axis=1) / (sigma * sigma)
                    sat = (u_vec <= 0.02) | (u_vec >= K - 1.02)
                    if not np.all(sat):
                        lam_hf = 1.0 / 0.10
                        A_mat = np.diag(np.where(sat, info_t * 5.0 + 1e3, info_t)) + lam_hf * P_hi
                        rhs = np.where(sat, (info_t * 5.0 + 1e3) * u_vec, info_t * u_vec)
                        u_vtn[v, :, n] = np.clip(np.linalg.solve(A_mat, rhs), 0.0, K - 1.0)

        w.fill(0.0)
        for v in range(V):
            top_ns = np.flatnonzero(p_vn[v] > 1e-7)
            p_sub = p_vn[v, top_ns]; p_sub /= p_sub.sum()
            for idx_n, n in enumerate(top_ns):
                pn = p_sub[idx_n]
                u_vec = u_vtn[v, :, n]
                k0v = np.minimum(np.floor(u_vec).astype(int), K - 2)
                al = u_vec - k0v
                for t in range(T):
                    w[v, t, n, k0v[t]] += pn * (1.0 - al[t])
                    w[v, t, n, k0v[t] + 1] += pn * al[t]

        B_est = np.zeros((V, T, M), dtype=float)
        B_est[:, :, is_b0] = 1.0
        B_est[:, :, is_vasc] = np.einsum("vtnk,nkm->vtm", w, S_obs)
        for _ in range(5):
            E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
            s_cur = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
            res = y_over_g - s_cur
            J_f = B_est - E_all[:, None, :]
            J_d = -(1.0 - f[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :]
            Hff = np.sum(W_eff * J_f * J_f, axis=(1, 2)) + 1e-10
            Hfd = np.sum(W_eff * J_f * J_d, axis=(1, 2))
            Hdd = np.sum(W_eff * J_d * J_d, axis=(1, 2)) + 1e-10
            gf = np.sum(W_eff * J_f * res, axis=(1, 2))
            gd = np.sum(W_eff * J_d * res, axis=(1, 2))
            det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-16)
            f = np.clip(f + np.clip((Hdd * gf - Hfd * gd) / det, -0.1, 0.1), 0.0, 0.5)
            d = np.clip(d + np.clip((-Hfd * gf + Hff * gd) / det, -0.4, 0.4), 0.2, 3.0)
        E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
        s_est = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
        if alt < n_alt - 1:
            gain = _b_fit_gain_joint(y, s_est, x, sigma, use_model_resid=(alt >= 1), prev_gain=gain)
    return f, d, w, gain
