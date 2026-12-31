from pathlib import Path
p=Path('solution/unet.inc')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('        # Spatial contrasts','''        if len(y) < 32:
            return model.vector_to_volume(th.from_numpy((y @ np.linalg.pinv(left[0]).T)[:,None,:]*patches[0,:,None]))

        # Spatial contrasts''')
s=s.replace('        for step in range(8):','''        trains = batch // 32
        train = np.arange(batch)//32
        active = np.ones(batch, dtype=bool)
        for step in range(8):''')
s=s[:s.index('            corr =')] + '''            # Estimate a separate coherent cortical interferer per train.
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
            k = min(len(patches),48 if final else 14)
            ids = np.argpartition(-energy,k-1,axis=1)[:,:k]
            B = mode*unit*np.sqrt(m)
            nuisance = np.concatenate((np.broadcast_to(U,(batch,m,2)), B[:,:,None]),axis=2)
            A = np.concatenate([D[ids],np.broadcast_to(nuisance[:,None],(batch,k,m,3))],axis=3)
''' + s[s.index('            obs ='):]
s=s.replace('for i in range(4):','for i in range(4 if final else 3):').replace('2.3,.02,.02]', '2.3,.02,.02,.18]').replace('np.eye(5)','np.eye(6)')
s=s.replace('            base = pred-pickup*cable','''            # Fit the intermittent background after removing the best private
            # field, reference and pickup. Normalize by calibrated row noise.
            solo = pred-v[best][:,5,:]*B
            innovation = (sensor-solo)/sigma
            z = (innovation*bg[train]).sum(1,keepdims=True)
            z = np.where(active[:,None],v[best][:,5,:]*unit*np.sqrt(m)/sigma,z)
            reliable = w[best]*active[:,None]
            def pool(x):
                return x.reshape(trains,32,m).sum(1)
            raw = pool(reliable*z*innovation)/pool(reliable*z*z).clip(1.e-5)
            raw = raw @ R
            raw /= np.linalg.norm(raw,axis=1,keepdims=True).clip(1.e-8)
            # Shrink the demixed mode towards its closest physical topography.
            h = (raw @ qt.T).reshape(trains,-1,3)
            loc = np.argmax(np.sum(h*h,axis=2),axis=1)
            atom = qt.reshape(-1,3,m)[loc]
            fitted = np.einsum('bi,bij->bj',h[np.arange(trains),loc],atom)
            frac = min(.96, .55+.11*step)
            next_bg = (1-frac)*raw + frac*fitted
            if step >= 2:
                intensity = abs(((cleaned @ R)*next_bg[train]).sum(1))/sigma[:,0]
                order = intensity.reshape(trains,32).argsort(1).argsort(1)
                active = order.ravel() >= 12
            base = pred-pickup*cable''')
s=s.replace('            gain *=','''            ratio = 1+np.clip(stepvec[:m],-.32,.42)
            bg = next_bg*ratio
            gain *=''').replace('gain *= 1+np.clip(stepvec[:m],-.32,.42)','gain *= ratio')
s=s.replace('            result.append(out.reshape(b,-1,3))','''            estimate = out.reshape(b,-1,3)
            size = estimate.norm(dim=(1,2),keepdim=True)
            result.append(estimate * (size.clamp(.35,1.65)/size.clamp_min(1.e-10)))''')
p.write_text(s)
