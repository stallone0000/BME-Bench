from pathlib import Path
p=Path('solution/unet.inc')
s=(Path('../../authoring')/Path.cwd().name/'r2/dev0.inc').read_text()
i=s.index('            # Fit the intermittent')
j=s.index('            base =')
s=s[:i]+'''            # Project out the fit of each private target before pooling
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
''' +s[j:]
s=s[:s.index('            WJ =',s.index('            base ='))]+'''            projected = denom @ jac
'''+s[s.index('            residual_jac ='):]
s=s.replace('            ratio =','            ratio =')
p.write_text(s)
