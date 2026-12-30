    def solve(self, field):
        # Eliminate moments analytically, solve projected tangent systems in mm.
        from scipy.signal import butter, sosfiltfilt
        n, length, channels = field.shape
        W = np.broadcast_to(self.whitening_matrix,(n,channels,channels)).copy()
        C = np.cov(self.noise.T)
        weights = np.ones((n,channels))
        r = np.tile([[0.,83.,0.],[0.,118.,198.]],(n,1,1))
        lo = np.array([[-60,53,-50],[-70,75,145]])
        hi = np.array([[60,115,50],[70,170,256]])
        tr = lambda x: x.swapaxes(-1,-2)
        d = np.diff(np.eye(n),axis=0)
        prior = np.kron(d.T@d,np.diag([.045]*3+[.065]*3))
        filt = butter(4,46,fs=250,output='sos')
        data = sosfiltfilt(filt, field,axis=1)
        for it in range(13):
            # One batched field evaluation for six location derivatives
            probes = r + np.concatenate((np.zeros((1,1,2,3)),
                       np.eye(6).reshape(6,1,2,3)*.003))
            mats = self.lead(probes.reshape(-1,2,3)).reshape(7,n,channels,6)
            A = W @ mats[0]
            P = np.linalg.pinv(A)
            X = W @ tr(data)
            U = P @ X
            resid = X - A @ U
            J = (W @ ((mats[1:]-mats[0])/.003)).transpose(1,0,2,3)
            J -= A[:,None] @ (P[:,None] @ J)
            jac = (J @ U[:,None]).reshape(n,6,-1)
            rhs = (jac @ resid.reshape(n,-1,1)).ravel()
            H = np.zeros((n,6,n,6))
            H[np.arange(n),:,np.arange(n)] = jac @ tr(jac)
            factor = 8 if it < 4 else 1
            reg = prior*factor
            step = np.linalg.solve(H.reshape(6*n,6*n)+reg+np.eye(6*n)*.002,
                                   rhs-reg@r.ravel()).reshape(r.shape)
            r = np.clip(r+np.clip(step,-17,17),lo,hi)
            if it in (3,6,9):
                # Remove the strongest inconsistent channel, then recompute
                # conditional innovations before rejecting a second one.
                B = self.lead(r)
                for _ in range(5):
                    A = W @ B
                    Q = W-A@(np.linalg.pinv(A)@W)
                    err = tr(Q) @ (Q @ tr(field))
                    z = np.max(abs(err),axis=2)/np.sqrt((Q**2).sum(1)+1e-20)
                    bad = np.where((z.max(1)>6.0)&(weights.sum(1)>channels-6))[0]
                    if not len(bad):
                        break
                    for i in bad:
                        weights[i,z[i].argmax()] = 0
                        keep = weights[i]>0
                        W[i] = 0
                        W[i][np.ix_(keep,keep)] = np.linalg.inv(
                              np.linalg.cholesky(C[np.ix_(keep,keep)]))
            if it>=10 and np.max(abs(step))<.003:
                break
        return r, W
