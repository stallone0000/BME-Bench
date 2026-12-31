    def drive(self, desired, load, excitation, sensors, preload):
        """Estimate dynamic loss surfaces on the bench sweep and invert in time order."""
        from scipy.optimize import least_squares
        from scipy.signal import lfilter
        if len(excitation)<100:
            return desired.copy()
        v = excitation[1:]
        dv = np.diff(excitation, axis=0)
        models = []
        for j in range(6):
            y = sensors[1:,j]
            X = np.c_[v, preload[1:]*v[:,j], v[:,j]**3]
            # Profile the linear response out of the nonlinear fit.
            def trial(p, coefficients=False):
                width, retention, span, pole = p
                delayed = lfilter([1-retention],[1,-retention],excitation[:-1,j])
                slide = np.tanh((v[:,j]-delayed)/span)
                design = np.c_[X, np.tanh(dv[:,j]/width), slide, slide*preload[1:]]
                design = lfilter([1.],[1.,-pole],design,axis=0)
                w = np.ones(len(y))
                for _ in range(4):
                    h = design.T*w
                    beta = np.linalg.solve(h@design+1.e-9*np.eye(11), h@y)
                    residual = y-design@beta
                    w = 1/(1+(residual/.006)**2)
                return beta if coefficients else residual
            fit = least_squares(trial,[.08,.78,.25,.3],bounds=([.01,.1,.05,.01],[.4,.99,.9,.8]),
                                loss='soft_l1',f_scale=.002,ftol=1.e-6)
            models.append((fit.x,trial(fit.x,True)))
        radius, decay, span, lag = np.stack([item[0] for item in models]).T
        coef = np.stack([item[1] for item in models])
        force, bow, drag, bias, slope = coef[:,6:].T
        u = np.zeros_like(desired)
        guide = np.zeros(6)
        for k in range(1,len(u)):
            A = coef[:,:6]+np.diag(force*load[k])
            goal = desired[k]-lag*desired[k-1]
            stick = bias+slope*load[k]
            x = u[k-1].copy()
            for _ in range(14):
                h = np.tanh((x-u[k-1])/radius)
                s = np.tanh((x-guide)/span)
                err = goal - A@x - bow*x**3 - drag*h - stick*s
                J = A + np.diag(3*bow*x*x+drag*(1-h*h)/radius+stick*(1-s*s)/span)
                dx = np.linalg.solve(J,err)
                x += np.clip(dx,-.19,.19)
                if np.linalg.norm(err)<1.e-10:
                    break
            guide = decay*guide+(1-decay)*x
            u[k] = x
        return u
