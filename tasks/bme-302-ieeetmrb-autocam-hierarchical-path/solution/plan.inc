    def solve_joints(self, costs, obs):
        import clarabel as cl
        import scipy.sparse as sp
        from arm import camera,STEP,ACC
        n = len(costs)
        target = np.stack([c.T_target[:3,3] for c in costs])
        goal = np.stack([(c.T_des@PICKUP)[:3,3] for c in costs])
        lo,hi = obs['box']*1000
        scale = np.tile(STEP,n)
        eye = sp.eye(n*6,format='csc')
        D = eye-sp.eye(n*6,k=-6,format='csc')
        D2 = D@D
        acc = sp.diags(np.tile(STEP/ACC,n))@D2
        lower = np.tile((costs[0].jointsLowerBounds-HOME)/STEP,n)
        upper = np.tile((costs[0].jointsUpperBounds-HOME)/STEP,n)
        v = np.zeros(n*6)
        config = cl.DefaultSettings()
        config.verbose = False
        config.max_threads = 1
        config.tol_gap_rel = 1e-6
        config.tol_feas = 1e-7
        def residual(q):
            T = camera(q)
            p = T[:,:3,3]
            ray = target-p
            d = np.linalg.norm(ray,axis=1)
            z = T[:,:3,2]
            return np.column_stack(((p-goal)*1000/19,(d-.11)*1000/2.0,
                  (ray/d[:,None]-z)*65, T[:,2,0]*120,
                  p*1000, d*1000,z[:,1]))
        def linearize(q):
            r = residual(q)
            J = np.stack([(residual(q+eps)-r)/1e-5 for eps in np.diag(STEP)*1e-5],axis=2)
            def blocks(M):
                return sp.bsr_matrix((M,np.arange(n),np.arange(n+1)),shape=(n*M.shape[1],6*n)).tocsc()
            return r,blocks(J[:,:8]),blocks(J[:,8:])
        for iteration in range(18):
            q = HOME+v.reshape(n,6)*STEP
            r,J,G = linearize(q)
            if iteration>=7 and np.mean(r[:,7]**2) < .005:
                break
            p = r[:,8:11]
            gaps = np.column_stack([lo-p,p-hi])
            face = gaps.argmax(1)
            if iteration<2:
                face[:] = 5
            axis = np.arange(n)*5+face%3
            sign = np.where(face<3,-1.,1.)
            side = sp.diags(sign)@G[axis]
            floor = G[2::5]
            depth = G[3::5]
            view = G[4::5]
            guard = sp.vstack([floor,depth,view,side],format='csc')
            slack = np.r_[p[:,2]-18.3,r[:,11]-90,r[:,12]-.36,gaps[np.arange(n),face]-.38]
            # Supporting halfspaces at all collocation nodes, including start segment.
            pieces = [guard]
            rhs = [slack]
            for fraction in (.25,.5,.75):
                mix = eye-(1-fraction)*D
                mid = HOME+(mix@v).reshape(n,6)*STEP
                xyz = camera(mid)[:,:3,3]*1000
                gaps_m = np.column_stack([lo-xyz,xyz-hi])
                face_m = gaps_m.argmax(1)
                if iteration < 2:
                    face_m[:] = 5
                axis_m = face_m%3
                sign_m = np.where(face_m<3,-1.,1.)
                sel = np.arange(n)
                base = xyz[sel,axis_m]
                jac = np.column_stack([(camera(mid+eps)[sel,axis_m,3]*1000-base)*sign_m/1e-5
                                       for eps in np.diag(STEP)*1e-5])
                pieces.append(sp.csr_matrix((jac.ravel(),np.arange(n*6),np.arange(n+1)*6),shape=(n,n*6))@mix)
                rhs.append(gaps_m[sel,face_m]-.18)
            guard = sp.vstack(pieces)
            slack = np.concatenate(rhs)
            A = sp.vstack([eye,-eye,D,-D,acc,-acc,-guard],format='csc')
            b = np.r_[upper,-lower,np.full(4*len(v),.9998),slack-guard@v]
            H = J.T@J + 1.45**2*(acc.T@acc) + .002*eye
            g = J.T@(r[:,:8].ravel()-J@v) - .002*v
            ans = cl.DefaultSolver(sp.triu(H,format='csc'),g,A,b,[cl.NonnegativeConeT(len(b))],config).solve()
            if 'Solved' not in str(ans.status):
                raise ValueError(str(ans.status))
            v = np.array(ans.x)
        return HOME+v.reshape(n,6)*STEP
