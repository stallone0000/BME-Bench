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
        lag = torch.arange(15.5,0,-1)
        k = lag**5*torch.exp(-lag)
        self.k = k/k.sum()
        self.mean = windows.mean((0,1))

    def translate(self,windows):
        return ((windows-self.mean)*self.k[None,:,None]).sum(1).view(-1,2,8)
PY
