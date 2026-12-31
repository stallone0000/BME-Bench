        # Revisit the original electrodes with the temporal estimate as a
        # prior. Permit large prior error only during rapid depolarization.
        valid = np.isfinite(leads)
        z = np.nan_to_num(leads)
        distance = np.min(abs(np.arange(len(z))[:,None]-triggers),axis=1)
        v = apparent.copy()
        precision = 25 - 21*np.exp(-.5*(distance/3.3)**2)
        for cutoff in (.11,.075):
            residual = z-v@field.T
            w = valid/(1+(residual/cutoff)**2)
            normal = (w@(field[:,:,None]*field[:,None,:]).reshape(12,9)).reshape(-1,3,3)
            rhs = (w*z)@field + precision[:,None]*apparent
            v = np.linalg.solve(normal+precision[:,None,None]*np.eye(3),rhs[...,None])[...,0]
        return v-baseline
