        def recover_run(power,lead,spectra):
            from scipy.linalg import eigh
            n,e,f,t = power.shape
            # Second-order contrasts largely reject the smooth spectral fields.
            # Normalize each channel/bin by its typical scatter, then pool
            # across sensors. Estimate both gain populations on a log scale.
            raw = power.astype(float)
            diff = np.abs(np.diff(raw,2,axis=2))
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                typical = np.nanmedian(diff,axis=(0,3),keepdims=True)
                level = np.nanmedian(diff/np.maximum(typical,1e-5),axis=(1,2,3))
            level = np.log(np.maximum(np.nan_to_num(level,nan=1.),1.e-4))
            centers = np.quantile(level,[.2,.8])
            for _ in range(6):
                lower = level < centers.mean()
                if not lower.any() or lower.all():
                    break
                centers = np.array([np.median(level[g]) for g in (lower,~lower)])
            if centers[1]-centers[0] > .29:
                ratio = np.exp(centers[0]-centers[1]).clip(.43,.63)
                power = raw / np.where(lower,ratio,1.)[:,None,None,None]
            s = lead.shape[1]
            x = np.nan_to_num(power.transpose(0,3,1,2).reshape(-1,e,f)).astype(float)
            x -= x.mean(2,keepdims=True)
            nominal = spectra.astype(float)
            lead = lead.astype(float)
            def design(p):
                return (lead.T[:,:,None]*(p-p.mean(1,keepdims=True))[:,None,:]).reshape(s,-1)
            observed = np.isfinite(power[:,:,0,:]).transpose(0,2,1).reshape(-1,e)
            # Start with conservative transient rejection, then refit with predicted residuals.
            scale = np.sqrt(np.mean(np.diff(x,2,axis=2)**2,axis=2)/6)
            keep = observed & (scale<.79)
            y = x.reshape(len(x),-1)
            filled = (x*keep[:,:,None]).reshape(y.shape)
            grid = np.arange(f)
            quad = np.polyfit(grid,np.log(nominal.T),2)
            shifts = np.linspace(-1.25,1.25,51)
            candidate = np.exp(quad[0,:,None,None]*(grid-shifts[:,None]+
                                        (quad[1]/(2*quad[0]))[:,None,None])**2)
            candidate -= candidate.mean(2,keepdims=True)
            # Find the spectral tuning of each fixed scalp field in the joint signal subspace.
            base = lead.copy()
            rotations = np.linspace(-1,1,41)
            fields = np.stack([np.roll(base,d,axis=0) for d in (-1,0,1)])
            mix = np.maximum(1-abs(rotations[:,None]-np.arange(-1,2)),0)
            heads = (mix@fields.reshape(3,-1)).reshape(-1,e,s)
            norm = (heads**2).sum(1)[:,:,None]*(candidate**2).sum(2)
            templates = np.einsum('der,rhf->drhef',fields,candidate).reshape(3,s,len(shifts),-1)
            for j in range(5):
                cov = filled.T@filled/len(x)
                vals,V = eigh(cov,subset_by_index=[e*f-16,e*f-1])
                U = V[:,vals>max(.11,vals[0]*2.2)]
                # The cap motion is common to all regions. Profile out tuning
                # for each displacement and reject one poorly observed region.
                if j == 4:
                    projected = (mix@(templates@U).reshape(3,-1)).reshape(len(mix),s,len(shifts),-1)
                    ratio = (projected**2).sum(3)/norm
                    score = np.sort(ratio.max(2),axis=1)[:,1:].sum(1)
                    rot = score.argmax()
                    lead = heads[rot]
                    choice = ratio[rot].argmax(1)
                    D = design(candidate[np.arange(s),choice])
                fitted = (filled@U)@U.T
                resid = np.mean((x-fitted.reshape(x.shape))**2,axis=2)
                keep = observed & (resid<.49)
                filled = np.where(keep[:,:,None],x,fitted.reshape(x.shape)).reshape(y.shape)
            P = np.eye(e*f)-np.linalg.pinv(D)@D
            # Estimate coherent interference outside the neural response space.
            # Use its time scores to recover the overlapping part of the mixing matrix.
            for j in range(4):
                cov = filled.T@filled/len(x)
                vals,V = eigh(P@cov@P,subset_by_index=[e*f-11,e*f-1])
                idx = vals > max(vals[0]*2.45,.12)
                U = V[:,idx].T
                H = (cov@U.T / vals[idx]).T
                B = np.vstack([D,H])
                Z = filled@np.linalg.pinv(B)
                fit = Z@B
                residual = (y-fit).reshape(x.shape)
                energy = np.sqrt((residual**2).mean(2))
                keep = observed & (energy<.64)
                filled = np.where(keep[:,:,None],x,fit.reshape(x.shape)).reshape(y.shape)
            # Sensor noise varies with contact. Pool quality only over inliers.
            noise = np.sqrt(np.sum(energy**2*keep,0)/keep.sum(0).clip(1)).clip(.07,.4)
            W = (keep/noise**2)
            def estimate(D,H, uncertainty=False):
                B = np.concatenate((D,H))
                k = len(B)
                view = B.reshape(k,e,f)
                gram = np.einsum('ief,jef->eij',view,view).reshape(e,-1)
                G = (W@gram).reshape(-1,k,k)
                G += np.diag([2.]*s+[.4]*len(H))
                rhs = (x*W[:,:,None]).reshape(y.shape)@B.T
                z = np.linalg.solve(G,rhs[:,:,None])[:,:,0]
                if uncertainty:
                    return z[:,:s],np.diagonal(np.linalg.inv(G),axis1=1,axis2=2)[:,:s]
                return z
            # Refine spectral registration with separated source cross-moments.
            for _ in range(2):
                Z = estimate(D,H)
                fitted = Z@np.vstack([D,H])
                residual = (y-fitted).reshape(x.shape)
                moment = np.einsum('ns,nef->sef',Z[:,:s],residual*W[:,:,None],optimize=True)
                denom = ((Z[:,:s]**2).T@W)
                err = np.einsum('sef,es->sf',moment,lead)/(denom*lead.T**2).sum(1)[:,None]
                target = err + (D.reshape(s,e,f)*lead.T[:,:,None]).sum(1)/(lead**2).sum(0)[:,None]
                dist = ((candidate-target[:,None,:])**2).sum(2)
                D = design(candidate[np.arange(s),dist.argmin(1)])
            z,var = estimate(D,H,True)
            # Remove the single-frame ridge prior from the marginal precision,
            # then condition on neighboring frames using the local noise estimates.
            z,var = [u.reshape(n,t,s).transpose(0,2,1) for u in (z,var)]
            delta = np.subtract.outer(np.arange(t),np.arange(t))
            R = .215*np.exp(-.235*delta**2)+np.eye(t)*.0005
            precision = np.maximum(1/var-2,0)
            lhs = np.linalg.inv(R) + precision[:,:,:,None]*np.eye(t)
            posterior = np.linalg.solve(lhs,(z/var)[:,:,:,None])[...,0]
            return posterior.clip(-2,2)

        runs = np.array_split(power,3) if len(power)>=24 else [power]
        return np.concatenate([recover_run(block,lead,spectra) for block in runs])
