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
        V, T, M = y.shape
        N, K, _A = spectra.shape
        is_b0 = b == 0.0; is_vasc = (b > 0.0) & (b <= 100.0); is_hi = b > 100.0
        b_hi = b[is_hi]; b_vasc = b[is_vasc]; S_obs = spectra[:, :, :int(is_vasc.sum())]
        obs = np.isfinite(y)

        def fit_aff(y_in, s_in, prev_g=None):
            s_safe = np.maximum(s_in, 1e-6)
            r_all = np.where(obs, y_in / s_safe - 1.0, 0.0)
            if prev_g is None:
                W = np.where(obs, s_in * s_in, 0.0)
            else:
                res = np.where(obs, y_in - prev_g * s_in, 0.0)
                u = np.abs(res) / (2.8 * max(sigma, 1e-4))
                rob = np.where(u < 1.3, 1.0, np.where(u < 3.0, (1.0 - ((u - 1.3) / 1.7) ** 2) ** 2, 0.0))
                W = np.where(obs, rob * s_in * s_in, 0.0)
            W00 = W.sum(axis=0); W01 = (W * x[:, None, None]).sum(axis=0); W11 = (W * (x * x)[:, None, None]).sum(axis=0)
            R0 = (W * r_all).sum(axis=0); R1 = (W * r_all * x[:, None, None]).sum(axis=0)
            det = np.maximum(W00 * W11 - W01 * W01, 1e-12)
            a0 = (W11 * R0 - W01 * R1) / det
            a1 = (-W01 * R0 + W00 * R1) / det
            a0 -= a0.mean(axis=0, keepdims=True)
            a1 -= a1.mean(axis=0, keepdims=True)
            return np.clip(1.0 + a0[None, :, :] + a1[None, :, :] * x[:, None, None], 0.45, 1.55)

        gain = np.ones((V, T, M))
        y_hi = y[:, :, is_hi]
        med_hi = np.nanmedian(y_hi, axis=1)
        d_grid = np.linspace(0.2, 3.0, 141)
        E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
        fin_hi = np.isfinite(med_hi); m_hi_z = np.where(fin_hi, med_hi, 0.0)
        one_m_f = np.clip(np.einsum("vm,gm->vg", m_hi_z, E_grid) / np.maximum(np.einsum("vm,gm->vg", fin_hi.astype(float), E_grid * E_grid), 1e-12), 0.5, 1.0)
        best_g = np.argmin(np.sum(np.where(fin_hi[:, None, :], (m_hi_z[:, None, :] - one_m_f[:, :, None] * E_grid[None, :, :]) ** 2, 0.0), axis=2), axis=1)
        d = d_grid[best_g].copy()
        f = np.clip(1.0 - one_m_f[np.arange(V), best_g], 0.01, 0.5)
        S0 = S_obs[:, :-1, :]; dS = S_obs[:, 1:, :] - S0
        w = np.zeros((V, T, N, K)); s_est = np.ones((V, T, M))
        for alt in range(4):
            if alt == 0: rob_w = obs.astype(float)
            else:
                res_all = np.where(obs, y - gain * s_est, 0.0)
                u_r = np.abs(res_all) / (2.8 * max(sigma, 1e-4))
                rob_w = np.where(obs, np.where(u_r < 1.5, 1.0, np.where(u_r < 3.2, (1.0 - ((u_r - 1.5) / 1.7) ** 2) ** 2, 0.0)), 0.0)
            W_eff = rob_w * gain * gain
            y_over_g = np.where(obs, y / np.maximum(gain, 0.45), 0.0)
            E_vasc = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
            z_vasc = y_over_g[:, :, is_vasc] - (1.0 - f[:, None, None]) * E_vasc[:, None, :]
            W_v = W_eff[:, :, is_vasc]
            cost_vn = np.zeros((V, N)); u_vtn = np.zeros((V, T, N))
            for v0 in range(0, V, 64):
                v1 = min(V, v0 + 64)
                zv = z_vasc[v0:v1]; Wv = W_v[v0:v1]; Wz = Wv * zv
                Wz2 = np.sum(Wv * zv * zv, axis=2)
                Wz_S0 = np.einsum("ctm,nkm->ctnk", Wz, S0); Wz_dS = np.einsum("ctm,nkm->ctnk", Wz, dS)
                W_S0S0 = np.einsum("ctm,nkm->ctnk", Wv, S0 * S0); W_S0dS = np.einsum("ctm,nkm->ctnk", Wv, S0 * dS); W_dSdS = np.einsum("ctm,nkm->ctnk", Wv, dS * dS)
                fc = f[v0:v1, None, None, None]; fc2 = fc * fc
                al = np.clip((fc * Wz_dS - fc2 * W_S0dS) / np.maximum(fc2 * W_dSdS, 1e-15), 0.0, 1.0)
                loss_k = Wz2[:, :, None, None] - 2.0 * fc * (Wz_S0 + al * Wz_dS) + fc2 * (W_S0S0 + 2.0 * al * W_S0dS + al * al * W_dSdS)
                bk = np.argmin(loss_k, axis=3)
                ci = np.arange(v1 - v0)[:, None, None]; ti = np.arange(T)[None, :, None]; ni = np.arange(N)[None, None, :]
                cost_vn[v0:v1] = np.sum(loss_k[ci, ti, ni, bk], axis=1)
                u_vtn[v0:v1] = bk + al[ci, ti, ni, bk]
            logp = -(cost_vn - cost_vn.min(axis=1, keepdims=True)) / (2.0 * sigma * sigma)
            p_vn = np.exp(np.clip(logp, -60.0, 0.0)); p_vn /= p_vn.sum(axis=1, keepdims=True)
            w.fill(0.0)
            for v in range(V):
                top = np.flatnonzero(p_vn[v] > 1e-6); ps = p_vn[v, top]; ps /= ps.sum()
                for j, n in enumerate(top):
                    uv = u_vtn[v, :, n]; k0 = np.minimum(np.floor(uv).astype(int), K - 2); al = uv - k0
                    for t in range(T):
                        w[v, t, n, k0[t]] += ps[j] * (1.0 - al[t])
                        w[v, t, n, k0[t] + 1] += ps[j] * al[t]
            B_est = np.zeros((V, T, M)); B_est[:, :, is_b0] = 1.0; B_est[:, :, is_vasc] = np.einsum("vtnk,nkm->vtm", w, S_obs)
            for _ in range(4):
                E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
                s_cur = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
                res = y_over_g - s_cur; J_f = B_est - E_all[:, None, :]
                J_d = -(1.0 - f[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :]
                Hff = np.sum(W_eff * J_f * J_f, axis=(1, 2)) + 1e-10; Hfd = np.sum(W_eff * J_f * J_d, axis=(1, 2)); Hdd = np.sum(W_eff * J_d * J_d, axis=(1, 2)) + 1e-10
                gf = np.sum(W_eff * J_f * res, axis=(1, 2)); gd = np.sum(W_eff * J_d * res, axis=(1, 2))
                det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-16)
                f = np.clip(f + np.clip((Hdd * gf - Hfd * gd) / det, -0.1, 0.1), 0.0, 0.5)
                d = np.clip(d + np.clip((-Hfd * gf + Hff * gd) / det, -0.4, 0.4), 0.2, 3.0)
            E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
            s_est = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
            if alt < 3:
                gain = fit_aff(y, s_est, prev_g=(gain if alt >= 1 else None))
        return f, d, w, gain
