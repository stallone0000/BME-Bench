    # Extension point
    def adjoint(self, channel_idx, region_idx):
        fine = self.fine_grade_spatial_filters.detach().numpy()
        coarse = self.coarse_grade_spatial_filters.detach().numpy()
        idx = region_idx.numpy()
        fields = fine[channel_idx.numpy()-1].copy()
        keep = idx > 0
        groups = idx[keep]
        fields[keep] += coarse[groups-1]/np.bincount(groups)[groups,None]
        return fields

    def recover(self, eeg, visible, fields, dynamics, sigma):
        from threadpoolctl import threadpool_limits
        from scipy import linalg
        with threadpool_limits(limits=1, user_api="blas"):
            return self._inverse(eeg, visible, fields, dynamics, sigma)

    def _inverse(self, eeg, visible, fields, dynamics, sigma):
        from scipy.linalg import solveh_banded

        # Fit the changing reference explicitly, dropping missing observations.
        # Stack one time sample of all eight currents and the reference together.
        c, t = eeg.shape
        p = t//20
        h = np.column_stack([fields, np.ones(c)])
        k = h.shape[1]
        a, b, q = dynamics
        # Precision from second-order innovations. The first two samples have
        # one-sided stencils, with both prehistory samples fixed at zero.
        iq = 1/q**2
        base = np.zeros((2*k+1,t,k))
        diag = base[0,:,:-1]
        diag[:] = iq.T
        diag[:-1] += (a[:,1:]**2*iq[:,1:]).T
        diag[:-2] += (b[:,2:]**2*iq[:,2:]).T
        base[k,:-1,:-1] = (-a[:,1:]*iq[:,1:]).T
        base[k,:-2,:-1] += (a[:,2:]*b[:,2:]*iq[:,2:]).T
        base[2*k,:-2,:-1] = (-b[:,2:]*iq[:,2:]).T
        base[0,:,-1] = 1e-8
        low, col = np.tril_indices(k)
        def estimate(reliability, gain):
            w = reliability / sigma[:,None]**2
            precision = (w*gain**2).T @ (h[:,low]*h[:,col])
            system = base.copy()
            system[low-col,:,col] += precision.T
            rhs = (h.T @ (w*gain*eeg)).T
            return solveh_banded(system.reshape(2*k+1,-1),rhs.ravel(),
                                 overwrite_ab=True,lower=True,check_finite=False).reshape(t,k).T

        # Fit the two contact coefficients with exact ensemble constraints
        # using the Schur complement for the two Lagrange multipliers.
        x = np.linspace(-1,1,p).repeat(20)
        def fit(signal, reliability):
            w = reliability / sigma[:,None]**2
            power = w*(signal**2)
            corr = w*(signal*(eeg-signal))
            normal = np.array([[power.sum(1)+80,power@x],
                               [power@x,power@(x*x)+80]]).transpose(2,0,1)
            inv = np.linalg.inv(normal)
            rhs = np.stack([corr.sum(1),corr@x],1)
            delta = np.einsum('ijk,ik->ij',inv,rhs)
            adj = np.linalg.solve(inv.sum(0),delta.sum(0))
            delta -= inv@adj
            return 1+delta[:,:1]+delta[:,1:]*x


        # Huber IRLS on standardized innovations, jointly alternating a full
        # AR(2) smoother with the exact two-parameter constrained gain fit.
        obs = visible.repeat(20,axis=1)
        w = obs.astype(float)
        gain = np.ones_like(eeg)
        for step in range(22):
            z = estimate(w,gain)
            signal = h@z
            err = np.abs((eeg-gain*signal)/sigma[:,None])
            cutoff = max(1.05, 3.5*.65**step)
            w = obs*(cutoff / np.maximum(cutoff,err))
            gain = fit(signal,w)
        return estimate(w,gain)[:-1].copy()
