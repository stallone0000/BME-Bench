#!/bin/bash
set -eu
cd /workspace
sed -i '/# EDIT BELOW/q' spectral.py
cat >>spectral.py <<'PY'
    def forward(self, eeg, lead, nuisance):
        import numpy as np
        # Work with patch covariances so electrode rejection costs little.
        x = eeg.numpy().astype(float)
        a = np.column_stack([lead,nuisance]).astype(float)
        spec = np.fft.rfft(x,axis=-1)
        spec[:,:,:5] = 0
        spec[:,:,[50,60]] = 0
        data = np.fft.irfft(spec,axis=-1)
        cov = data @ data.transpose(0,2,1) / 200
        active = (cov.diagonal(axis1=1,axis2=2)>1e-6)
        hf = (np.abs(spec[:,:,65:95])**2).mean(-1)
        excess = hf / np.median(hf,axis=1,keepdims=True).clip(.001)
        prior = active / np.maximum(1,excess/2.2)**2
        weight = prior.copy()
        for k in range(6):
            at = a.T * weight[:,None,:]
            inv = np.linalg.solve(at @ a + .001*np.eye(11),at)
            if k == 5:
                break
            r = np.eye(26)-a @ inv
            var = ((r @ cov)*r).sum(-1)
            # Correct for leverage before comparing residual energy.
            err = var / (r*r).sum(-1).clip(.05)
            relative = err / np.median(err,axis=1,keepdims=True).clip(.001)
            weight = prior / np.maximum(1,relative/1.36)**2.5

        w = inv[:,:8]
        u = w @ data
        # Two orthogonal tapers give symmetric patch coverage.
        tt = np.arange(200)+.5
        tap = np.sqrt(2)*np.sin(np.arange(1,3)[:,None]*np.pi*tt/200)
        tapered = (u[:,:,None,:]*tap).reshape(-1,1,200)
        mag = self.stft(torch.from_numpy(tapered),200).numpy().reshape(len(u),8,2,101)
        power = (mag**2).mean(2) / 1e4
        floor = np.median(power[:,:,30:49],axis=2)*1.2
        pa = power[:,:,7:15].sum(2)
        pb = power[:,:,15:27].sum(2)
        contrast = .775*np.log((pb-10*floor).clip(.45)/(pa-6*floor).clip(.8)*16/9)

        # Signed coordination from band-limited cross spectra.
        band = np.fft.rfft(u*tap[0],axis=-1)[:,:,7:15]
        c = (band @ band.conj().transpose(0,2,1)).real
        p = c.diagonal(axis1=1,axis2=2)
        idx = np.arange(8)
        pair = c[:,idx,(idx+1)%8]/np.sqrt(p*np.roll(p,-1,1)).clip(1e-7)
        return torch.tensor(np.column_stack((1.65*pair,contrast.clip(-3,3))),dtype=torch.float32)
PY
sed -i '/# EDIT BELOW/q' model.py
cat >>model.py <<'PY'
    def _batch(self, pair):
        # Vectorized frozen decoder for calibration gradients.
        h = self.fusion(pair[:,0],pair[:,1])
        down = self.builder.down_proj
        base = nn.functional.linear(h,down.weight[:,:8],down.bias)
        delta = self.roi_embeddings @ down.weight[:,8:].T
        z = torch.relu(base[:,None,:]+delta)
        weights = torch.cat([m.weight[:,:8] for m in self.output_layers])
        return (weights*(h[:,None,:]+z @ self.builder.up_proj.weight[:8].T)).sum(2)

    def calibrate(self, windows, bold):
        import numpy as np
        from scipy.optimize import minimize
        # Smooth causal responses. Fit both branches through the nonlinear atlas.
        data = windows.view(-1,16,2,8)
        self.center = data.mean((0,1))
        data = data-self.center
        lag = torch.arange(15.5,0,-1)
        bump = torch.exp(-.5*((lag[:,None]-torch.arange(1.,16.,1.5))/1.18)**2)
        bump /= bump.sum(0)
        bank = torch.einsum('ntbc,tk->nbck',data,bump)
        d = bank.shape[-1]
        def loss(raw):
            par = torch.tensor(raw,dtype=torch.float32,requires_grad=True).view(2,8,d+1)
            w,b = par[:,:,:d],par[:,:,d]
            x = (bank*w).sum(3)+b
            res = self._batch(x)-bold
            kernel = w @ bump.T
            val = res.square().sum()/32
            val = val + .27*w.square().sum()+.1*b.square().sum()
            val = val + .65*(kernel[0]-kernel[1]).square().sum()
            val = val + 1.6*kernel.diff(n=2).square().sum()
            grad, = torch.autograd.grad(val,par)
            return float(val.detach()),grad.flatten().numpy().astype(float)
        init = np.zeros((2,8,d+1))
        init[:,:,2:5] = .28
        out = minimize(loss,init.ravel(),jac=True,method='L-BFGS-B',
                       options={'maxiter':48,'ftol':1e-8,'maxcor':8})
        params = torch.tensor(out.x,dtype=torch.float32).view(2,8,d+1)
        self.fir = torch.einsum('bck,tk->tbc',params[:,:,:d],bump)
        self.offset = params[:,:,d]

    def translate(self, windows):
        x = windows.view(-1,16,2,8)-self.center
        return ((x*self.fir).sum(1)+self.offset).clamp(-5,5)
PY
