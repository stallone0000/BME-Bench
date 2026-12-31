    def forward(self, model, features):
        import numpy as np
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api='blas'):
            return self.reconstruct(model, features)

    def reconstruct(self, model, features):
        import numpy as np
        y, sigma, relative, patches, left, delta = features

        if len(y) < 32:
            return model.vector_to_volume(th.from_numpy((y @ np.linalg.pinv(left[0]).T)[:,None,:]*patches[0,:,None]))

        # Spatial contrasts cancel most of the moving reference. Compare the two
        # endpoint nuisance subspaces to locate the acquisition discontinuity.
        def contrast(rows):
            z = rows - np.median(rows,axis=1,keepdims=True)
            z /= np.maximum(np.median(abs(z),axis=1,keepdims=True),1.e-12)
            z = z.clip(-4,4)
            return z-z.mean(1,keepdims=True)

        # Find the exterior pickup mode in contrasts where neural fields are
        # weak, then estimate the full loading by cross-covariance.
        m = y.shape[1]
        center = np.eye(m)-1/m
        topo = center@(left+.5*delta)
        topo /= np.linalg.norm(topo,axis=1,keepdims=True).clip(1.e-9)
        basis = topo.transpose(1,0,2).reshape(m,-1)
        cov = basis@basis.T
        high = np.linalg.inv(cov/cov.diagonal().mean()+np.eye(m)*.18)
        def mode(z):
            score = z@high
            weight = np.linalg.eigh(score.T@score)[1][:,-1]
            c = z.T@(score@weight)
            return c/np.maximum(c.std(),1.e-10)

        z = contrast(y)
        ends = len(y)*2//5
        a,b = mode(z[:ends]), mode(z[-ends:])
        evidence = ((z@high@a)**2 - (z@high@b)**2) / np.maximum((z*z).sum(1),1.e-12)
        cuts = np.arange(ends,len(y)-ends+1,32)
        split = cuts[np.argmax(np.cumsum(evidence)[cuts-1])]
        result = []
        for sl in (slice(None,split),slice(split,None)):
            result.append(self.epoch(model, y[sl], sigma[sl], relative,
                                     patches, left, delta, mode(z[sl])))
        return model.vector_to_volume(th.cat(result))

    def epoch(self, model, y, sigma, relative, patches, left, delta, cable):
        import numpy as np
        batch,m = y.shape
        gain = np.ones(m)
        mix = .5
        prior = np.zeros(len(patches))
        sensor = y/relative
        trains = batch // 32
        train = np.arange(batch)//32
        active = np.ones(batch, dtype=bool)
        for step in range(8):
            final = step == 7
            scale = gain/relative
            D = (left+mix*delta)*scale[None,:,None]
            # Scale nuisance columns into the same numerical range as D.
            unit = np.median(sigma)*5
            U = np.stack([scale,cable/relative],1)*unit
            R = np.eye(m)-U@np.linalg.pinv(U)
            reg = [.29,.16,.095,.06,.04,.025,.018,.015,.012][step]
            noise = np.hypot(sigma,reg*np.median(abs(sensor@R),1,keepdims=True))
            matrix = D.transpose(1,0,2).reshape(m,-1)
            cov = matrix @ matrix.T
            cov /= cov.diagonal().mean()
            cov += U@U.T/unit**2
            precision = np.linalg.inv(cov+np.eye(m)*(.07 if step<2 else .03))
            diag = precision.diagonal()
            error = np.zeros_like(sensor)
            for _ in range(8):
                proposal = error+(sensor-error) @ precision / diag
                shrink = np.maximum(0,1-2.4*noise/np.maximum(abs(proposal),1e-9))
                error = .5*error+.5*proposal*shrink
            cleaned = sensor-error*(abs(error)>1.6*noise)
            qt = np.linalg.qr(R@D,mode='reduced')[0].transpose(0,2,1).reshape(-1,m)
            # Estimate a separate coherent cortical interferer per train.
            # Start with robust sensor PCA, then use the residual updates below.
            if step == 0:
                z = (cleaned @ R) / sigma
                z /= np.maximum(z.std(1, keepdims=True), 1.e-8)
                bg = np.linalg.svd(z.clip(-4,4).reshape(trains,32,m),
                                   full_matrices=False)[2][:,0]
            bg = bg @ R
            bg /= np.maximum(np.linalg.norm(bg,axis=1,keepdims=True), 1.e-10)
            mode = bg[train] * active[:,None]
            # Rank-one downdate of the projected three-component Gram matrix.
            # This scores all patches without rebuilding each QR per train.
            f = (bg @ qt.T).reshape(trains,-1,3)
            remain = 1 - np.sum(f*f,2)
            residual = cleaned - (cleaned*mode).sum(1,keepdims=True)*mode
            corr = (residual @ qt.T).reshape(trains,32,-1,3)
            energy = np.einsum('btki,btki->btk',corr,corr)
            cross = np.einsum('btki,bki->btk',corr,f)
            energy += cross**2 / remain[:,None,:].clip(.008) * active.reshape(-1,32,1)
            energy = energy.reshape(batch,-1)
            k = min(len(patches),36 if final else 10)
            ids = np.argpartition(-energy,k-1,axis=1)[:,:k]
            B = mode*unit*np.sqrt(m)
            nuisance = np.concatenate((np.broadcast_to(U,(batch,m,2)), B[:,:,None]),axis=2)
            A = np.concatenate([D[ids],np.broadcast_to(nuisance[:,None],(batch,k,m,3))],axis=3)
            obs = sensor[:,None,:]
            std = noise[:,:,None]
            w = 1/(1+(error[:,None,:]/(2*std))**2)
            for i in range(4 if final else 3):
                At = (A*w[...,None]).swapaxes(-1,-2)
                H = At @ A + np.diag([2.3,2.3,2.3,.02,.02,.18])*(std**2)[...,None]
                v = np.linalg.solve(H,At @ obs[...,None])
                pred = (A@v)[...,0]
                diff = (obs-pred)/std
                w = 1/(1+(diff/(2.8 if i==0 else 3.6))**4)
            amp = np.linalg.norm(v[...,:3,0],axis=-1)
            nll = -np.logaddexp(-.5*diff**2,-4.9).sum(-1)
            nll += .5*np.linalg.slogdet(H)[1]+2*np.log(amp.clip(.55,1.65))
            nll += .5*((amp-amp.clip(.6,1.6))/.12)**2
            logits = prior[ids]-nll
            logits -= logits.max(1,keepdims=True)
            if final:
                v = v[...,:3,:]
                break
            prob = np.exp(logits)
            prob /= prob.sum(1,keepdims=True)
            count = np.bincount((ids//len(model.xyz)).ravel(),prob.ravel(),minlength=10)
            count = np.convolve(count,[.18,.64,.18],mode='same')
            prior = np.repeat(np.log(count+2),len(model.xyz))

            # Profile out the local moments and three interference amplitudes.
            # Project the gain, pickup and conductivity Jacobians onto the
            # weighted residual space before pooling across trials.
            rows = np.arange(batch)
            best = (rows, logits.argmax(1))
            J = A[best]
            wt = w[best]/noise**2
            pred = pred[best]
            pickup = v[best][:,4,:]*unit/relative
            # Project out the fit of each private target before pooling
            # evidence for the train-specific nuisance field. Its length
            # and common reference are not identifiable.
            WJ = J*wt[:,:,None]
            JJ = J.transpose(0,2,1)@WJ + np.eye(6)*1.e-6
            denom = np.linalg.solve(JJ,WJ.transpose(0,2,1))
            z = v[best][:,5,:]*unit*np.sqrt(m)
            def pool(x):
                return x.reshape(trains,32,-1).sum(1)
            weight = wt*z**2
            diag = pool(weight)
            info = -pool((WJ*z[:,:,None]**2) @ denom).reshape(trains,m,m)
            info += np.eye(m)*(diag+.08*diag.mean(1,keepdims=True))[:,:,None]
            rhs = pool(wt*z*(sensor-pred))
            raw = (bg + np.linalg.solve(info,rhs[...,None])[...,0]) @ R
            raw /= np.linalg.norm(raw,axis=1,keepdims=True).clip(1.e-8)
            # Shrink the demixed mode towards its closest physical topography.
            h = (raw @ qt.T).reshape(trains,-1,3)
            loc = np.argmax(np.sum(h*h,axis=2),axis=1)
            atom = qt.reshape(-1,3,m)[loc]
            fitted = np.einsum('bi,bij->bj',h[np.arange(trains),loc],atom)
            frac = min(.88,.24+.12*step)
            next_bg = (1-frac)*raw + frac*fitted
            if step == 6:
                # Distinguish off trials by the demixed background contrast
                # relative to the fitted target field.
                target = (J[:,:,:3] @ v[best][:,:3,:])[...,0] @ R
                intensity = abs(v[best][:,5,0])*unit / np.hypot(target.std(1), sigma[:,0])
                order = intensity.reshape(trains,32).argsort(1).argsort(1)
                active = (order.ravel() >= 12) | (intensity > .42)
            base = pred-pickup*cable
            field = (delta[ids[best]]@v[best][:,:3,:])[...,0]*scale
            jac = np.concatenate((base[:,:,None]*np.eye(m),pickup[:,:,None]*np.eye(m),
                                  field[:,:,None]),axis=2)
            projected = denom @ jac
            residual_jac = (jac-J@projected)*wt[:,:,None]
            G = residual_jac.reshape(batch*m,-1).T
            hess = G@jac.reshape(batch*m,-1)
            grad = G@(sensor-pred).ravel()
            # Fix the mean gain and both unidentifiable cable coordinates.
            constraints = np.zeros((3,2*m+1))
            constraints[0,:m] = gain
            constraints[1,m:2*m] = 1
            constraints[2,m:2*m] = cable
            hess += 1.e4*constraints.T@constraints + np.eye(2*m+1)*.5
            stepvec = np.linalg.solve(hess,grad)
            ratio = 1+np.clip(stepvec[:m],-.32,.42)
            bg = next_bg*ratio
            gain *= ratio
            gain /= gain.mean()
            cable += stepvec[m:2*m]
            cable -= cable.mean()*gain
            cable /= np.maximum(cable.std(),1.e-8)
            mix = np.clip(mix+stepvec[-1],0,1)
        # Each surviving spatial token votes for a source map. The extra
        # query token carries zero mass. Pool in chunks to bound memory.
        result=[]
        for start in range(0,batch,32):
            sl = slice(start,start+32)
            value = patches[ids[sl],:,None]*v[sl,:,None,:,0]
            value = th.from_numpy(value.reshape(len(value),k,-1)).transpose(1,2)
            b,c,_ = value.shape
            key = th.zeros_like(value)
            key[:,0] = th.from_numpy(logits[sl])
            qkv = th.zeros((b,3*c,1),dtype=value.dtype)
            qkv[:,0] = math.sqrt(c)
            qkv[:,c] = -1000
            out = QKVAttention(1)(qkv,th.cat([key,value],1))
            estimate = out.reshape(b,-1,3)
            size = estimate.norm(dim=(1,2),keepdim=True)
            result.append(estimate * (size.clamp(.35,1.65)/size.clamp_min(1.e-10)))
        return th.cat(result)

