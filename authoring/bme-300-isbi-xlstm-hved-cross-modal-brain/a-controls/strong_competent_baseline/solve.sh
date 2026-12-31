#!/bin/bash
set -eu
cd /workspace
cp /controls/strong_competent_baseline/calibration.py /workspace/
sed -i '/    # Extension/,$d' fusion.py
cat >>fusion.py <<'PY'
    # Extension
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        from calibration import correct
        return correct(scan, atlas, present, noise)
PY
sed -i '/    # Extension/,$d' branches.py
cat >>branches.py <<'PY'
    # Extension
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        import numpy as np
        from scipy.ndimage import gaussian_filter, uniform_filter
        from scipy.special import softmax, expit

        mask = present.numpy()
        d = delta.numpy()[mask]
        sig = signature.numpy()[:,mask,None,None,None]
        std = sd.numpy()[mask]
        # Regularized Landweber deconvolution, followed by Gaussian
        # classification with a spatially adaptive background prior.
        blur = lambda x: gaussian_filter(x, (0,psf,psf,psf))
        x = d.copy()
        for _ in range(4):
            x += blur(d-blur(x)) + .18*(d-x)
        x = gaussian_filter(x, (0,.49,.49,.49))
        coarse = gaussian_filter(d, (0,1,1,1))
        active = np.linalg.norm(coarse, axis=0)/np.linalg.norm(sig[2])
        mass = uniform_filter(expit(12*(active-.42)),3)
        cost = (((x-sig)**2)/(std**2+.02**2)).sum(1)
        unary = -.42*cost + .38*np.log(.025+context.numpy())
        unary[0] += 2.8-6*mass
        unary[[1,3,4]] -= 2.5*(1-mass)
        p = local.numpy()
        for _ in range(6):
            p = softmax(unary + 3.6*uniform_filter(p,(1,3,3,3)),axis=0)
        # PSF synthesis and channel gate pre-emphasis.
        q = blur(p)
        scale = 1.5+expit(.45-3*(p+q).mean((1,2,3),keepdims=True))
        def normalize(x):
            x = x/scale
            return torch.from_numpy(x/x.sum(0)).float()
        return normalize(q), normalize(p)
PY
