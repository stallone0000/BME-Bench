        if not waves:
            out[k] = h
            continue
        # Refine the axis from the phase derivative of the fitted pattern.
        # The coefficients describe a shared pattern, while a shift causes
        # an azimuthally modulated phase error even within one plane.
        deriv = coef.copy()
        deriv[:,0::2] = coef[:,1::2]*np.array(frequencies)[None,:,None]
        deriv[:,1::2] = -coef[:,0::2]*np.array(frequencies)[None,:,None]
        slope = (b@deriv).reshape(Z,A,14)
        jac = np.concatenate([np.broadcast_to(-dirs,(Z,A,2)),
                             -u[:,None,None]*dirs],axis=2).reshape(-1,4)
        d = (slope*slope).sum(-1).ravel()
        rhs = (slope*residual.reshape(Z,A,14)).sum(-1).ravel()
        system = jac.T@(jac*d[:,None])
        axis += np.linalg.solve(system+1e-6*np.eye(4),jac.T@rhs).clip(-.5,.5)
        origin = radius()
        out[k] = h
        for j, f in enumerate(frequencies):
            cs,sn = wave(f)
            out[k] -= cs*coef[:,2*j,0,None,None]+sn*coef[:,2*j+1,0,None,None]
