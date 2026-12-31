    def forward(self, model, features):
        import numpy as np
        y, sigma, relative, patches, left, delta = features
        batch, m = y.shape
        gain = np.ones(m)
        mix = .5
        prior = np.zeros(len(patches))
        for step in range(9):
            # Continue if the last relative channel updates still vary appreciably.
            final = step == 8 or (step >= 4 and np.std(inc) <= .008)
            scale = gain/relative
            D = (left + mix*delta)*scale[None,:,None]
            sensor = y/relative
            reg = .012 if final else [.16,.10,.055,.035,.028,.020,.015,.012][step]
            noise = np.hypot(sigma,reg*np.median(abs(sensor),1,keepdims=True))
            # Predict each electrode conditionally on its neighbors. Remove
            # isolated large innovations before forming a spatial shortlist.
            matrix = D.transpose(1,0,2).reshape(m,-1)
            cov = matrix @ matrix.T
            precision = np.linalg.inv(cov/cov.diagonal().mean()+np.eye(m)*(.055 if step<2 else .025))
            diag = precision.diagonal()
            error = np.zeros_like(sensor)
            for _ in range(8):
                proposal = error+(sensor-error) @ precision / diag
                shrink = np.maximum(0,1-2.4*noise/np.maximum(abs(proposal),1e-9))
                error = .5*error+.5*proposal*shrink
            cleaned = sensor-error*(abs(error)>1.6*noise)
            qt = np.linalg.qr(D,mode='reduced')[0].transpose(0,2,1).reshape(-1,m)
            corr = (cleaned @ qt.T).reshape(batch,-1,3)
            energy = np.einsum('bki,bki->bk',corr,corr)
            k = 96 if final else 32
            ids = np.argpartition(-energy,k-1,axis=1)[:,:k]
            A = D[ids]
            obs = sensor[:,None,:]
            std = noise[:,:,None]
            w = 1/(1+(error[:,None,:]/(2*std))**2)
            for i in range(4):
                At = (A*w[...,None]).swapaxes(-1,-2)
                H = At @ A + np.eye(3)*(std**2)[...,None]*2.3
                v = np.linalg.solve(H,At @ obs[...,None])
                diff = (obs-(A@v)[...,0])/std
                w = 1/(1+(diff/(2.8 if i==0 else 3.6))**4)
            # Robust marginal support likelihood with a broad amplitude prior.
            amp = np.linalg.norm(v[...,0],axis=-1)
            nll = -np.logaddexp(-.5*diff**2,-4.9).sum(-1)
            nll += .5*np.linalg.slogdet(H)[1]+2*np.log(amp.clip(.55,1.65))
            nll += .5*((amp-amp.clip(.6,1.6))/.12)**2
            logits = prior[ids]-nll
            logits -= logits.max(1,keepdims=True)
            if final:
                break
            prob = np.exp(logits)
            prob /= prob.sum(1,keepdims=True)
            # Pool posterior occupancy to learn the width distribution.
            count = np.bincount((ids//len(model.xyz)).ravel(),prob.ravel(),minlength=10)
            count = np.convolve(count,[.18,.64,.18],mode='same')
            prior = np.repeat(np.log(count+2),len(model.xyz))
            # Alternating robust sensor calibration.
            pred = (A@v)[...,0]
            valid = prob[:,:,None]*w/std**2
            inc = (valid*pred*(obs-pred)).sum((0,1))/(valid*pred**2).sum((0,1))
            gain *= 1+np.clip(1.16*inc,-.32,.42)
            gain /= gain.mean()
            deriv = (delta[ids]@v)[...,0]*scale
            orth = deriv-(A@np.linalg.solve(H,At@deriv[...,None]))[...,0]
            change = (valid*orth*(obs-pred*(1+inc))).sum()/(valid*orth**2).sum()
            mix = np.clip(mix+change,0,1)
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
        return model.vector_to_volume(th.cat(result))
