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
        from scipy.sparse import csr_matrix
        from scipy.linalg import solve
        n = len(self.rest)
        m = self.topology
        W = csr_matrix(((m.neighbour_weights/m.neighbour_weights_sum[:,None]).numpy().ravel(),
                         (np.repeat(np.arange(n),9),m.neighbours.numpy().ravel())),
                       shape=(n,len(m.control_pts))).toarray()
        self.decoder = solve(W.T@W+.002*np.eye(W.shape[1]),W.T,assume_a='pos')
        xy = self.rest[:,:2]
        u,v = (2*(xy-xy.min(0))/np.ptp(xy,axis=0)-1).T
        self.plane = np.c_[np.ones(n),u,v]
        self.rim = np.maximum(abs(u),abs(v))>.999
        self.levels = []
        for stride in (4,2):
            h,w = ((np.array(self.shape)-1)//stride+1)
            gy,gx = np.indices((h,w)).reshape(2,-1)
            B = np.maximum(0,1-abs(gx-(u[:,None]+1)*(w-1)/2))*np.maximum(0,1-abs(gy-(v[:,None]+1)*(h-1)/2))
            inside = (gx>0)&(gy>0)&(gx<w-1)&(gy<h-1)
            D = np.eye(w*h)[inside]
            L = 4*D-np.roll(D,1,1)-np.roll(D,-1,1)-np.roll(D,w,1)-np.roll(D,-w,1)
            L = L[:,inside]
            self.levels.append((B[:,inside],L.T@L))

    def update(self, tracks, pose, previous_surface):
        from scipy.linalg import solve
        if not hasattr(self,'decoder'):
            self.prepare()
        f,c = self.K[:2],self.K[2:4]
        fb = f[0]*self.K[4]
        base = (self.rest-pose[:3,3])@pose[:3,:3]
        z = base[:,2]
        q = tracks[:,3]
        ok = tracks[:,2]>0
        disparity = fb/np.maximum(tracks[:,2],1.)
        # Rectification estimated on the rigid border.
        y = disparity-fb/z
        weights = q**2*ok*self.rim
        for tau in (2.,1.,.8,.8,.8):
            a = self.plane.T*weights
            bias = self.plane@solve(a@self.plane+.3*np.eye(3),a@y)
            weights = q*ok*self.rim/(1+((bias-y)/tau)**2)
        flow = (tracks[:,:2]-c)/f*z[:,None]-base[:,:2]
        # Coarse-to-fine vector M-estimation with a bending penalty.
        def smooth(Y,quality,delta,reg):
            weights = quality**2
            for j,(B,H) in enumerate(self.levels):
                for mult in ((4.,2.,1.5) if j==0 else (1.3,1.,1.)):
                    a = B.T*weights
                    out = B@solve(a@B+reg*(.17 if j==0 else 1.)*H,a@Y,assume_a='pos')
                    err = np.linalg.norm(Y-out,axis=1)
                    weights = quality/(1+(err/(mult*delta))**2)**1.5
            return out,err
        uv,err = smooth(flow,q,.12,.15)
        depth = fb/np.maximum(disparity-bias,1.)-z
        dz,_ = smooth(depth[:,None],q*ok*(err<.18),.82,1.1)
        corrected = np.c_[(base[:,:2]+uv)/z[:,None]*f+c,z+dz[:,0]]
        return self.decoder@(self.lift(corrected,pose)-self.rest)
FIELD
