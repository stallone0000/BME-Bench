        m,s = len(paired),len(basis)
        inside = basis.max(0)>0
        design = np.column_stack((basis[:,inside].T,np.ones(inside.sum())))
        y = np.linalg.lstsq(design,paired[:,inside].T,rcond=None)[0][:s]
        out = []
        for X,v in zip(response.transpose(1,0,2).astype(float),y):
            x = X[:m]
            I = np.eye(x.shape[1])
            L = np.diff(I,2,axis=0)
            # Smooth impulse response with robust reweighting and leave-one-out tuning.
            def solve(reg):
                w = np.ones(m)
                for j in range(7):
                    A = x.T*w
                    H = np.linalg.solve(A@x+reg*(L.T@L+.035*I),A)
                    b = H@v
                    err = v-x@b
                    w = 1/(1+(err/.18)**2)
                loo = err/(1-(x*H.T).sum(1)).clip(.1)
                return np.log1p((loo/.13)**2).mean(),b
            beta = min((solve(r) for r in [.015,.06,.25,1.,4.]),key=lambda a:a[0])[1]
            out.append(X[m:]@beta)
        return np.column_stack(out).clip(-4,4)
