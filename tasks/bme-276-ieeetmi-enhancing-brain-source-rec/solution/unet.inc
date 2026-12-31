    def forward(self, model, features):
        import numpy as np
        y, sigma, relative, patches, left, delta = features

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
            corr = (cleaned @ qt.T).reshape(batch,-1,3)
            energy = np.einsum('bki,bki->bk',corr,corr)
            k = min(len(patches),72 if final else 24)
            ids = np.argpartition(-energy,k-1,axis=1)[:,:k]
            A = np.concatenate([D[ids],np.broadcast_to(U,(batch,k,m,2))],axis=3)
            obs = sensor[:,None,:]
            std = noise[:,:,None]
            w = 1/(1+(error[:,None,:]/(2*std))**2)
            for i in range(4):
                At = (A*w[...,None]).swapaxes(-1,-2)
                H = At @ A + np.diag([2.3,2.3,2.3,.02,.02])*(std**2)[...,None]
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

            # Profile out the local moments and both interference amplitudes.
            # Project the gain, pickup and conductivity Jacobians onto the
            # weighted residual space before pooling across trials.
            rows = np.arange(batch)
            best = (rows, logits.argmax(1))
            J = A[best]
            wt = w[best]/noise**2
            pred = pred[best]
            pickup = v[best][:,4,:]*unit/relative
            base = pred-pickup*cable
            field = (delta[ids[best]]@v[best][:,:3,:])[...,0]*scale
            jac = np.concatenate((base[:,:,None]*np.eye(m),pickup[:,:,None]*np.eye(m),
                                  field[:,:,None]),axis=2)
            WJ = J*wt[:,:,None]
            JJ = J.transpose(0,2,1)@WJ
            JJ += np.eye(5)*1.e-6
            projected = np.linalg.solve(JJ,WJ.transpose(0,2,1)@jac)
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
            gain *= 1+np.clip(stepvec[:m],-.32,.42)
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
            result.append(out.reshape(b,-1,3))
        return th.cat(result)

