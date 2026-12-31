    def drive(self, desired, load, excitation, sensors, preload):
        """Robust nonlinear autoregressive calibration and bounded inverse control."""
        from scipy.optimize import least_squares
        U = excitation[1:]
        D = np.diff(excitation,axis=0)
        # Identify arbitrary cross-coupling, first-order lag, rate and
        # saturation, cubic compliance and all load interactions.
        from scipy.signal import lfilter
        history = lfilter([.2],[1,-.8],excitation[:-1],axis=0)
        h = np.tanh((U-history)/.25)
        X = np.c_[U, sensors[:-1], D, np.tanh(D/.065), U**3, U*preload[1:,None],h,h*preload[1:,None]]
        B = []
        for y in sensors[1:].T:
            weights = np.ones(len(y))
            for it in range(10):
                H = X.T*weights
                beta = np.linalg.solve(H@X+.0001*np.eye(X.shape[1]),H@y)
                residual = X@beta-y
                weights = 1/(1+(residual/.005)**2)
            B.append(beta)
        G,A,V,F,C,L,P,Q = np.split(np.array(B),8,axis=1)
        guide = np.zeros(6)
        out = np.zeros_like(desired)
        for k in range(1,len(out)):
            prev = out[k-1]
            goal = desired[k]-A@desired[k-1]
            H = G+load[k]*L
            S = P+load[k]*Q
            def fun(x):
                d = x-prev
                return H@x+V@d+F@np.tanh(d/.065)+C@(x**3)+S@np.tanh((x-guide)/.25)-goal
            def jac(x):
                return H+V+F*((1-np.tanh((x-prev)/.065)**2)/.065)+C*(3*x*x)+4*S*(1-np.tanh((x-guide)/.25)**2)
            out[k] = least_squares(fun,prev,jac=jac,bounds=(-2.3,2.3),
                                   gtol=1e-11,ftol=1e-11,xtol=1e-11).x
            guide = .8*guide+.2*out[k]
        return out
