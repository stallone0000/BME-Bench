#!/bin/bash
set -eu
cd /workspace
sed -i '/    # Extension/,$d' fusion.py
cat >>fusion.py <<'PY'
    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        import numpy as np
        z,y,x = np.mgrid[tuple(slice(-1,1,complex(0,n)) for n in scan.shape[1:])]
        design = np.stack([1+x*0,x,y,z,x*x,y*y,z*z,x*y,x*z,y*z],-1).reshape(-1,10)
        delta = torch.zeros_like(scan)
        sd = torch.ones_like(scan)
        for k in np.flatnonzero(present.numpy()):
            sigma = noise[k].item()
            s, a = scan[k].numpy(), atlas[k].numpy()
            corrected = np.sqrt(np.maximum(s*s-sigma**2,.01))
            r = np.log(corrected/a).ravel()
            outside = ((x*x+y*y+z*z)>.81).ravel()
            w = outside.astype(float)
            for step in range(6):
                xt = design.T*w
                b = np.linalg.solve(xt@design,xt@r)
                field = design@b
                w = outside/(1+((r-field)/(.02+2.5*sigma))**2)
            gain = np.exp(-field.reshape(a.shape))
            diff = corrected*gain-a
            delta[k] = torch.from_numpy(diff)
            sd[k] = torch.from_numpy(np.hypot(gain*sigma,.014))
        return delta.clamp(-1,1),sd.clamp(.01,1)
PY
sed -i '/    # Extension/,$d' branches.py
cat >>branches.py <<'PY'
    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        import numpy as np
        from scipy.ndimage import gaussian_filter as smooth
        from scipy.special import softmax
        m = present.numpy()
        d = delta.numpy()[m]
        sig = signature.numpy()[:,m]
        u = sd.numpy()[m]
        # Estimate a mass center from denoised lesion contrast, with a soft crop prior.
        grid = np.indices(d.shape[1:],dtype='f')
        grid -= (np.array(d.shape[1:],dtype='f')[:,None,None,None]-1)/2
        r = np.linalg.norm(grid, axis=0)
        g = smooth(d,(0,.85,.85,.85))
        contrast = np.linalg.norm(g, axis=0) / np.linalg.norm(sig[2])
        m = np.clip((contrast-.28)*3,0,1)*np.clip(12-r,0,1)
        c = (grid*m).sum((1,2,3))/max(m.sum(),1)
        rad = np.linalg.norm(grid-c[:,None,None,None],axis=0)
        from scipy.special import expit
        prior = np.stack([expit((rad-8.5)*1.6), expit((4-rad)*2),
                          expit((rad-5.6)*2)*expit((8.5-rad)*1.6),
                          expit((rad-3.8)*2)*expit((5.6-rad)*2),
                          expit((2.1-rad)*2)])
        costs = ((d-sig[:,:,None,None,None])**2/(u*u+.033**2)).sum(1)
        # Potts mean field with coarse spatial and class-frequency priors.
        base = -.28*costs + 1.3*np.log(prior+.0001) + .28*np.log(.02+context.numpy())
        p = local.numpy()
        for i in range(5):
            p = softmax(base+1.6*smooth(p,(0,.93,.93,.93)),axis=0)
        # Unmix on the simplex with a partial-volume prior.
        q = smooth(p,(0,psf,psf,psf)).reshape(5,-1)
        w = 1/(u.reshape(len(sig.T),-1)**2+.016**2)
        y = d.reshape(len(sig.T),-1)
        L = np.linalg.norm(sig,2)**2*w.max(0)+12
        f = q.copy()
        for i in range(10):
            f -= (sig@((sig.T@f-y)*w)+12*(f-q))/L
            c = (np.sort(f,axis=0)[::-1].cumsum(0)-1)/np.arange(1,6,dtype='f')[:,None]
            f = np.maximum(f-c.max(0),0)
        return torch.from_numpy(f.reshape(p.shape)).clamp(0,1), torch.from_numpy(p)
PY
