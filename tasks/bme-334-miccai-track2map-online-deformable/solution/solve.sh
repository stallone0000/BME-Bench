#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def estimate(/,$d' run.py
cat >>run.py <<'CAMERA'
    def estimate(self, tracks, prior, stats, previous, surface):
        from scipy.spatial.transform import Rotation
        # Use the clamped perimeter in the rest lattice.
        rim = np.ones(self.shape,bool)
        rim[1:-1,1:-1] = False
        ok = rim.ravel() & (tracks[:,3]>0)
        xyz = self.rest[ok]
        obs = tracks[ok]
        f,c = self.K[:2],self.K[2:4]
        R = previous[:3,:3].copy()
        t = previous[:3,3].copy()

        # Reinitialize if the lifted boundary fit predicts a smaller median.
        def residual(r,b):
            p = (xyz-b)@r
            return np.linalg.norm(p[:,:2]/p[:,2,None]*f+c-obs[:,:2],axis=1)
        valid = obs[:,2]>0
        candidates = [(R,t)]
        if valid.sum()>=6:
            a = obs[valid]
            lifted = np.c_[(a[:,:2]-c)/f,np.ones(len(a))]*a[:,2,None]
            r,b = self._solve_rigid(torch.tensor(lifted),torch.tensor(xyz[valid]))
            candidates.append((r.numpy(),b.numpy()))
        if prior is not None:
            candidates.append((prior[:3,:3],prior[:3,3]))
        R,t = min(candidates,key=lambda pair: np.median(residual(*pair)))
        # Robust bundle step in the current optical frame.
        scale = 1.42-.65*obs[:,3]
        for cutoff in (5.,2.,1.,.72,.72,.72):
            p = (xyz-t)@R
            x,y = p[:,:2].T/p[:,2]
            inv = 1/p[:,2]
            z = np.zeros_like(x)
            A = np.stack((np.c_[x*y,-1-x*x,y,-inv,z,x*inv],
                          np.c_[1+y*y,-x*y,-x,z,-inv,y*inv]),axis=1)*f[None,:,None]
            e = obs[:,:2]-c-np.c_[x,y]*f
            weight = scale**-2/(1+np.sum(e**2,axis=1)/(cutoff*scale)**2)**2
            J = A.reshape(-1,6)
            At = J.T*np.repeat(weight,2)
            inc = np.linalg.solve(At@J+1e-9*np.eye(6),At@e.ravel())
            t = t+R@inc[3:]
            R = R@Rotation.from_rotvec(inc[:3]).as_matrix()
        # On stable segments accumulate observations instead of chasing jitter.
        old = previous[:3,:3]
        d = Rotation.from_matrix(old.T@R).as_rotvec()
        u = old.T@(t-previous[:3,3])
        motion = np.linalg.norm(((xyz-previous[:3,3])@old-(xyz-t)@R),axis=1)
        gate = .12 if stats and stats['flow_dir_std']<.6 else .18
        if np.median(motion)<gate:
            self.hold = getattr(self,'hold',1)+1
            if not hasattr(self,'started'):
                return np.zeros(6)
            d,u = d/self.hold,u/self.hold
        else:
            self.started = True
            self.hold = 1
        # Invert the left Jacobian for a body-frame translational increment.
        v = u-.5*np.cross(d,u)+np.cross(d,np.cross(d,u))/12
        return np.r_[d,v]
CAMERA
sed -i '/^    def update(/,$d' deformation.py
cat >>deformation.py <<'FIELD'
    def prepare(self):
        from scipy.linalg import solve
        from scipy.spatial.distance import cdist
        from scipy.sparse import csr_matrix
        n = len(self.rest)
        xy = self.rest[:,:2]
        u,v = (2*(xy-xy.min(0))/np.ptp(xy,axis=0)-1).T
        # Smooth clamped patch modes, with long and short spatial scales.
        window = (1-u*u)*(1-v*v)
        centers = np.mgrid[-1:1:9j,-1:1:9j].reshape(2,-1).T
        dist = cdist(np.c_[u,v],centers,'sqeuclidean')
        self.B = window[:,None]*np.c_[np.ones(n),u,v,
            .55*np.exp(-dist/(2*.31**2)),.11*np.exp(-dist/(2*.20**2))]
        self.P = np.c_[np.ones(n),u,v]
        # Truncate very weak modes; fit controls to the final readout geometry.
        U,s,_ = np.linalg.svd(self.B,full_matrices=False)
        self.B = U[:,s>.075]*s[s>.075]
        m = self.topology
        W = csr_matrix(((m.neighbour_weights/m.neighbour_weights_sum[:,None]).numpy().ravel(),
                         (np.repeat(np.arange(n),9),m.neighbours.numpy().ravel())),
                       shape=(n,len(m.control_pts))).toarray()
        # Compensate for the edge strains introduced by sparse interpolation.
        lattice = np.arange(n).reshape(self.shape)
        i = np.r_[lattice[:-1,:].ravel(),lattice[:,:-1].ravel()]
        j = np.r_[lattice[1:,:].ravel(),lattice[:,1:].ravel()]
        D = csr_matrix((np.tile([1.,-1.],len(i)),
                        (np.repeat(np.arange(len(i)),2),np.stack([i,j],1).ravel())),
                       shape=(len(i),n))
        M = (W+.42*(D.T@(D@W))).T
        self.decoder = solve(M@W+.001*np.eye(W.shape[1]),M,assume_a='pos')


    def update(self, tracks, pose, previous_surface):
        from scipy.linalg import solve
        if not hasattr(self,'B'):
            self.prepare()
        B = self.B
        f,c = self.K[:2],self.K[2:4]
        fb = f[0]*self.K[4]
        base = (self.rest-pose[:3,3])@pose[:3,:3]
        z = base[:,2]
        q = tracks[:,3]
        valid = q>0
        sd = 1.42-.65*q
        # Robust vector regression of angular offsets at reference depth.
        def fit(A,y,w,lam):
            lhs = A.T*w
            return solve(lhs@A+lam*np.eye(A.shape[1]),lhs@y,assume_a='pos')
        y = ((tracks[:,:2]-c)/f*z[:,None]-base[:,:2])
        w = valid*q**2
        for k in (.4,.18,.105,.085,.085,.085):
            smooth = B@fit(B,y,w,.004)
            r = np.linalg.norm(y-smooth,axis=1)
            w = valid*sd**-2/(1+(r/(sd*k))**2)**2
        # A drift plane in disparity is confounded with axial camera motion.
        # Fit it jointly with the depth change, using exact inverse-depth residuals.
        measured = tracks[:,2]
        valid_z = valid & (measured>0) & (r<.18)
        target = fb/np.maximum(measured,1)-fb/z
        dz = np.zeros_like(z)
        w = valid_z*q**2
        for k in (1.6,1.,.85,.85,.85):
            jac = -fb/(z+dz)**2
            A = np.column_stack((jac[:,None]*B,.42*self.P))
            beta = fit(A,target+fb/z-fb/(z+dz)+jac*dz,w,.104)
            dz = B@beta[:-3]
            bias = .42*self.P@beta[-3:]
            err = target+fb/z-fb/(z+dz)-bias
            w = valid_z*sd**-2/(1+(err/(k*sd))**2)**2
        corrected = np.c_[(base[:,:2]+smooth)/z[:,None]*f+c,z+dz]
        world = self.lift(corrected,pose)
        return self.decoder@(world-self.rest)
FIELD
