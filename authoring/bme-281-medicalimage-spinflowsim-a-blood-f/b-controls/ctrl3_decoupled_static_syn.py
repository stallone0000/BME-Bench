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
        is_hi = b > 100.0
        is_vasc = (b > 0.0) & (b <= 100.0)
        b_hi = b[is_hi]
        b_vasc = b[is_vasc]
        S_obs = spectra[:, :, :int(is_vasc.sum())]
        gain = np.ones((V, T, M), dtype=np.float64)
        med_hi = np.nanmedian(y[:, :, is_hi], axis=1)
        d_grid = np.linspace(0.2, 3.0, 141)
        E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
        fin = np.isfinite(med_hi); mz = np.where(fin, med_hi, 0.0)
        omf = np.clip(np.einsum("vm,gm->vg", mz, E_grid) / np.maximum(np.einsum("vm,gm->vg", fin.astype(float), E_grid * E_grid), 1e-12), 0.5, 1.0)
        bg = np.argmin(np.sum(np.where(fin[:, None, :], (mz[:, None, :] - omf[:, :, None] * E_grid[None, :, :]) ** 2, 0.0), axis=2), axis=1)
        d = d_grid[bg]
        f = np.clip(1.0 - omf[np.arange(V), bg], 0.0, 0.5)
        # Static average vascular spectrum across phases
        med_v = np.nanmedian(y[:, :, is_vasc], axis=1)
        E_v = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
        B_hat = (med_v - (1.0 - f[:, None]) * E_v) / np.maximum(f[:, None], 0.02)
        fin_v = np.isfinite(B_hat)
        B_z = np.where(fin_v, B_hat, 0.0)
        diff = np.where(fin_v[:, None, None, :], B_z[:, None, None, :] - S_obs[None, :, :, :], 0.0)
        sse = np.sum(diff * diff, axis=3)  # (V, N, K)
        flat = np.argmin(sse.reshape(V, N * K), axis=1)
        n_b, k_b = np.divmod(flat, K)
        w = np.zeros((V, T, N, K), dtype=np.float64)
        w[np.arange(V)[:, None], np.arange(T)[None, :], n_b[:, None], k_b[:, None]] = 1.0
        return f, d, w, gain
