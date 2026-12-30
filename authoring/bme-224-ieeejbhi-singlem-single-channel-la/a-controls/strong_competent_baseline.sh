#!/bin/bash
source /controls/integrate.sh
cat >> adapter.py <<'PY'
        from scipy.fft import dct
        import math
        n, k = 464, 164
        basis = torch.tensor(dct(np.eye(n),norm='ortho'),device=x.device,dtype=x.dtype)
        c = x @ basis
        tail2 = c.square().sort().values[:,:n-k].sum(1)
        a = c.clone().requires_grad_()
        f = self.model.receive(a @ basis.T).flatten(1)
        target = self.model.receive(x)
        # Exact diagonal of the feature Gauss-Newton metric plus both
        # physical penalties (including the exact DFT band projection).
        curv = torch.zeros_like(c)
        for j in range(128):
            row, = torch.autograd.grad(f[:,j].sum(),a,retain_graph=True)
            curv.addcmul_(row,row,value=1.e6/128)
        del f, a
        band_weight = 2*torch.fft.rfft(basis.T,norm='ortho')[:,48:182].abs().square().sum(1)
        curv += .36*(1+band_weight)/tail2[:,None]
        # Progressive sensitivity pruning, reoptimizing the survivors
        # as the packet budget contracts. Warm start each smaller fit.
        z = c.clone()
        for count,steps in [(300,24),(240,28),(200,32),(180,36),(164,330)]:
            ids = (curv*z.square()).topk(count).indices
            design = basis.T[ids]
            amp = torch.nn.Parameter(z.gather(1,ids))
            optimizer = torch.optim.LBFGS([amp],lr=1.,max_iter=steps,
                                           history_size=30,line_search_fn="strong_wolfe",
                                           tolerance_change=1.e-10)
            best = torch.full_like(tail2,torch.inf)
            values = amp.detach().clone()
            def closure():
                optimizer.zero_grad()
                y = (amp[:,None] @ design).squeeze(1)
                e = y-x
                band = 2*torch.fft.rfft(e,norm='ortho')[:,48:182].abs().square().sum(1)
                error = (self.model.receive(y)-target).square().mean((1,2,3))*1.e6
                scores = error + .36*(band+e.square().sum(1))/tail2
                with torch.no_grad():
                    values.copy_(torch.where((scores<best)[:,None],amp,values))
                    best.copy_(torch.minimum(best,scores))
                total=scores.sum()
                total.backward()
                return total
            optimizer.step(closure)
            z = torch.zeros_like(c).scatter_(1,ids,values)
            del optimizer, design
        return (z*128).round().short()
PY
