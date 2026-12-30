    def advance(self, frame, body, drive):
        from .runtime import RATE
        f = frame
        self.bias = drive/RATE
        H = 10
        if not f.k:
            self.prev = np.zeros(9)
            self.plan = np.zeros((H,9))
            self.U = np.kron(np.tril(np.ones((H,H))),np.diag(RATE))
            self.D = np.eye(9*H)-np.eye(9*H,k=-9)
        for _ in range(2):
            self.plan = self.optimize(f, RATE)
        self.prev = self.plan[0].copy()
        self.plan = np.vstack([self.plan[1:], self.plan[-1]*.7])
        delta = np.clip(np.clip(self.prev,-1,1)-self.bias,-.85,.85)*RATE + drive
        return np.clip(f.command+delta,-LIMIT,LIMIT)-f.command-drive

    def linearize(self, f, rate):
        # Derivatives of the tendon state, including memory on reversal.
        robot = self.robot
        cmd = f.command + np.cumsum(self.plan*rate, axis=0)
        enc, z = f.encoder, robot.z
        E = Z = np.zeros((9,self.plan.size))
        q, J = [], []
        a = f.response
        for i,c in enumerate(cmd):
            enc = enc + a*(c-enc)
            E = E+a[:,None]*(self.U[i*9:i*9+9]-E)
            mix = np.clip((abs(z-enc)-robot.b)/.07+.5,0,1)
            mix[::3] = 1.
            Z = Z+mix[:,None]*(E-Z)
            z = np.clip(z,enc-robot.b,enc+robot.b)
            q.append(robot.gain*(.45*enc+.55*z))
            J.append(robot.gain[:,None]*(.45*E+.55*Z))
        q = np.array(q)
        samples = q[:,None]+np.vstack([np.zeros(9),np.eye(9)*.001])
        pts = robot.fast.shape(samples.reshape(-1,9)*.001)*1e3
        pts = pts.reshape(len(cmd),10,-1,3)
        base = pts[:,0]
        jac = (pts[:,1:]-base[:,None]).transpose(0,2,3,1)/.001
        jac = (jac.reshape(len(q),-1,9) @ np.array(J)).reshape(*base.shape,-1)
        return cmd,base,jac

    def optimize(self, f, rate):
        from scipy import sparse
        import clarabel as cl
        H, n = len(self.plan), self.plan.size
        cmd, p, J = self.linearize(f,rate)
        A = J[:,-1].reshape(-1,n)
        e = (p[:,-1]-f.goals[:H]).ravel()
        v = self.plan.ravel()
        acc = self.D@v
        acc[:9] -= self.prev
        rho,eta = .55,10.
        Q = A.T@A + eta*self.D.T@self.D + (rho+.12)*np.eye(n)
        g = A.T@e + rho*v + eta*self.D.T@acc
        Q[:9,:9] += .15*np.eye(9)
        g[:9] += .15*(v[:9]-self.bias)
        # Closest material coordinates on each of the two exclusion surfaces.
        zones = f.zones[:H]
        r = p[:,None,:-1]-zones[:,:,None,:3]
        b = np.diff(p,axis=1)[:,None]
        tau = np.clip(-(r*b).sum(-1)/(b*b).sum(-1),0,1)
        offset = r+tau[...,None]*b
        dist = np.linalg.norm(offset,axis=3)
        seg = dist.argmin(axis=2)
        i,j = np.indices(seg.shape)
        i,j,k = i.ravel(),j.ravel(),seg.ravel()
        d = dist[i,j,k]
        gap = d-zones[i,j,3]
        t = tau[i,j,k,None,None]
        slope = (1-t)*J[i,k]+t*J[i,k+1]
        G = np.einsum('ij,ijk->ik',offset[i,j,k]/np.maximum(1e-6,d[:,None]),slope)
        # Two clearance costs and a bounded trajectory update.
        S = np.vstack([G,G])
        h = np.r_[gap-6.6,gap-5.5]
        m = len(h)
        cost = np.r_[np.full(2*H,1.8),np.full(2*H,45.)]
        Q = sparse.block_diag([Q, sparse.diags(cost)],format='csc')
        bounds = np.tile([12.,7.,7.],3*H)
        M = np.vstack([np.eye(n),-np.eye(n),self.U,-self.U])
        rhs = np.r_[1-v,1+v,bounds-cmd.ravel(),bounds+cmd.ravel(),h]
        rhs[:9] = np.minimum(rhs[:9], .85+self.bias-v[:9])
        rhs[n:n+9] = np.minimum(rhs[n:n+9], .85-self.bias+v[:9])
        C = sparse.bmat([[M,None],[-S,-sparse.eye(m)]],format='csc')
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.max_iter = 35
        sol = cl.DefaultSolver(sparse.triu(Q,format='csc'),np.r_[g,np.zeros(m)],C,rhs,
                               [cl.NonnegativeConeT(len(rhs))],settings).solve()
        return self.plan+np.array(sol.x[:n]).reshape(H,9)
