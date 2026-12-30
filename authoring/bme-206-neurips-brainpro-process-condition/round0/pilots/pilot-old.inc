    # Extension point
    def recover(self, eeg, visible, fields, dynamics, sigma):
        from scipy.linalg import solveh_banded

        # Marginalize neither the changing reference nor the missing observations.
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
            system[low-col,:,col] += precision.T.repeat(20,axis=1)
            rhs = (h.T @ ((w*gain).repeat(20,axis=1)*eeg)).T
            return solveh_banded(system.reshape(2*k+1,-1),rhs.ravel(),
                                 overwrite_ab=True,lower=True,check_finite=False).reshape(t,k).T

        # Fit the two contact coefficients with exact ensemble constraints
        # using the Schur complement for the two Lagrange multipliers.
        x = np.linspace(-1,1,p)
        def fit(signal, reliability):
            w = reliability / sigma[:,None]**2
            power = w*(signal**2).reshape(c,p,20).sum(-1)
            corr = w*(signal*(eeg-signal)).reshape(c,p,20).sum(-1)
            normal = np.array([[power.sum(1)+80,power@x],
                               [power@x,power@(x*x)+80]]).transpose(2,0,1)
            inv = np.linalg.inv(normal)
            rhs = np.stack([corr.sum(1),corr@x],1)
            delta = np.einsum('ijk,ik->ij',inv,rhs)
            adj = np.linalg.solve(inv.sum(0),delta.sum(0))
            delta -= inv@adj
            return 1+delta[:,:1]+delta[:,1:]*x

        # A loss of contact changes the statistics of an entire acquisition
        # packet. Its fast residual is informative even with poor initial gains.
        gain = np.ones_like(visible,float)
        w = visible.astype(float)
        for step in range(22):
            z = estimate(w,gain)
            signal = h@z
            resid = ((eeg-gain.repeat(20,1)*signal)/sigma[:,None]).reshape(c,p,20)
            hf = np.mean(np.diff(resid,axis=2)**2,axis=2)/2
            energy = np.mean(resid**2,axis=2)
            cutoff = (6.,3.7,2.7,2.25,2.1)[min(step,4)]
            score = (.62*energy+.38*hf)/cutoff
            w = visible / (1+score**(2 if step==0 else 5))
            gain = fit(signal,w)
        return estimate(w,gain)[:-1].copy()
