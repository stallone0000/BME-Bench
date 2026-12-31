#!/bin/bash
set -eu
cd /workspace
sed -i '/# EDIT BELOW/q' spectral.py
cat >>spectral.py <<'PY'
    def forward(self,eeg,lead,nuisance):
        # Robust source fit with joint reference/ocular projection,
        # channel Huber weights, tapered band estimates, signed coherency.
        n = len(eeg)
        a = torch.cat([lead,nuisance],dim=1)
        valid = eeg.std(-1)>1e-5
        f = torch.fft.rfft(eeg)
        f[:,:,:4]=0
        f[:,:,[50,60]]=0
        x = torch.fft.irfft(f)
        wt = valid.float()
        for i in range(5):
            at = a.T*wt[:,None,:]
            u = torch.linalg.solve(at@a+.01*torch.eye(11),at) @ x
            err = (x-a@u).square().mean(-1).sqrt()
            wt = valid*(1.4*err.median(1,keepdim=True).values/err.clamp(min=.01)).clamp(max=1)
        u = u[:,:8]*torch.hann_window(200)
        m = self.stft(u.reshape(-1,1,200),200).view(n,8,-1).square()
        noise = m[:,:,29:48].mean(-1)
        p = (m[:,:,7:15].sum(-1)-8*noise).clamp(min=500)
        q = (m[:,:,15:27].sum(-1)-12*noise).clamp(min=400)
        band = torch.fft.rfft(u)[:,:,7:15]
        c = (band*band.roll(-1,1).conj()).real.sum(-1)
        v = band.abs().square().sum(-1)
        phase = c/(v*v.roll(-1,1)).sqrt().clamp(min=.001)
        return torch.cat([phase*1.6,(.75*torch.log(q/p)).clamp(-3,3)],1)
PY
sed -i '/# EDIT BELOW/q' model.py
cat >>model.py <<'PY'
    def calibrate(self,windows,bold):
        # Different FIR per source and branch, explicit intercept, second
        # difference penalty and joint quasi-Newton fit through frozen readout.
        data = windows.reshape(-1,16,2,8)
        self.center = data.mean((0,1))
        data = data-self.center
        lag = torch.arange(15.5,0,-1)
        prior = torch.exp(-.5*((lag-5.5)/2)**2)
        w = (prior/prior.sum())[:,None,None].repeat(1,2,8).requires_grad_()
        b = torch.zeros(2,8,requires_grad=True)
        opt = torch.optim.LBFGS([w,b],max_iter=55,line_search_fn='strong_wolfe')
        def closure():
            opt.zero_grad()
            x = (data*w).sum(1)+b
            y = self(x[:,0],x[:,1])
            loss = (y-bold).square().sum()/32
            loss = loss+.35*w.square().sum()+6*w.diff(n=2,dim=0).square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.fir = w.detach()
        self.bias = b.detach()

    def translate(self, windows):
        data = windows.reshape(-1,16,2,8)
        return (((data-self.center)*self.fir).sum(1)+self.bias).clamp(-5,5)
PY
