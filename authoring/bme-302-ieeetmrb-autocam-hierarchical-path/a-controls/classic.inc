    def solve_joints(self,costs,obs):
        from scipy.spatial.transform import Rotation
        from arm import camera, STEP, ACC
        import scipy.sparse as sp
        import clarabel
        # Project normal view onto the safe top side of fixture while
        # preserving true distance and horizontal azimuth.
        P = np.stack([c.T_target[:3,3] for c in costs])
        dirs = np.stack([c.T_target[:3,1] for c in costs])
        N = len(P)
        roof = obs['box'][1,2]+.00035
        dirs[:,2] = np.maximum(dirs[:,2],(roof-P[:,2])/.11)
        dirs[:,:2] *= (np.sqrt(1-dirs[:,2]**2)/np.linalg.norm(dirs[:,:2],axis=1))[:,None]
        z = -dirs
        x = np.cross([0,0,1],z)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        target = np.stack([x,np.cross(z,x),z],axis=2)
        W = (P-.155*z-BASE[:3,3])@BASE[:3,:3]
        d = np.linalg.norm(W,axis=1)
        ab = np.c_[np.arctan2(W[:,0],W[:,2]),-np.arcsin(W[:,1]/d)]
        shaft = BASE[:3,:3]@Rotation.from_euler('YX',ab).as_matrix()
        hand = Rotation.from_matrix(shaft.transpose(0,2,1)@target).as_euler('ZYX')
        ref = np.c_[ab,d,hand]
        # Full horizon dynamic projection in weighted differential IK metric.
        def errors(q):
            T = camera(q)
            p = T[:,:3,3]
            r = P-p
            length = np.linalg.norm(r,axis=1)
            return np.c_[(p-P+.11*z)/.019,(length-.11)/.002,
                          (r/length[:,None]-T[:,:3,2])*65,T[:,2,0]*120]
        U = np.diag(STEP)*1.e-5
        E = errors(ref)
        jac = np.stack([(errors(ref+eps)-E)*1e5 for eps in U],axis=2)
        J = sp.block_diag(list(jac),format='csc')
        v = ((ref-HOME)/STEP).ravel()
        I = sp.eye(6*N,format='csc')
        D = I-sp.eye(N*6,k=-6)
        B = sp.diags(np.tile(STEP/ACC,N))@D@D
        L = np.tile((costs[0].jointsLowerBounds-HOME)/STEP,N)
        R = np.tile((costs[0].jointsUpperBounds-HOME)/STEP,N)
        H = J.T@J+.001*I
        g = -H@v
        H = sp.triu(H+1.45**2*(B.T@B),format='csc')
        opt = clarabel.DefaultSettings()
        opt.verbose = False
        opt.max_threads = 1
        opt.tol_gap_rel = 1.e-6
        for _ in range(4):
            q = HOME+v.reshape(N,6)*STEP
            if _ == 1:
                # Correct the dynamic projection with another trajectory IK pass.
                E = errors(q)
                jac = np.stack([(errors(q+eps)-E)*1e5 for eps in U],axis=2)
                J = sp.block_diag(list(jac),format='csc')
                H = J.T@J+.001*I
                g = J.T@E.ravel()-H@v
                H = sp.triu(H+1.45**2*(B.T@B),format='csc')
            def safety(q):
                T = camera(q)
                p = T[:,:3,3]
                return np.c_[1000*(p[:,2]-roof),1000*np.linalg.norm(p-P,axis=1)-90,
                             T[:,1,2]-.36]
            s = safety(q)
            G = sp.block_diag(list(np.stack([(safety(q+eps)-s)*1e5 for eps in U],axis=2)))
            A = sp.vstack([I,-I,D,-D,B,-B,-G],format='csc')
            rhs = np.r_[R,-L,np.full(24*N,.9998),s.ravel()-G@v]
            sol = clarabel.DefaultSolver(H,g,A,rhs,[clarabel.NonnegativeConeT(len(rhs))],opt).solve()
            assert 'Solved' in str(sol.status)
            v = np.array(sol.x)
        return HOME+v.reshape(N,6)*STEP
