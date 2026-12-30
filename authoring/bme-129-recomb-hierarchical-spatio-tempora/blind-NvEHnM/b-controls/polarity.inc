        # Conditional Gaussian predictor, followed by a discrete sign search.
        f0 = torch.nn.functional.normalize(init,dim=1)
        base = scanner(windows(f0.mT@f0,avg,dev,D),record['mixing'],
                       record['nuisance']+.5*record['motion'])
        bits = (torch.arange(128)[:,None] >> torch.arange(8)) & 1
        patterns = (1-2*bits).repeat_interleave(2,1).double()
        masks = patterns[:,:,None]*patterns[:,None,:]
        def residual(q):
            return sum((a-b).nan_to_num().square().flatten(1).sum(1)
                       for a,b in zip(self(base*q),obs))
        # Minimize conditional frame losses with the other frames initialized
        # to the sign-averaged expectation, then do greedy single-pair moves.
        orient = masks.mean(0).repeat(k,1,1)
        for parity in range(2):
            trials = []
            for mask in masks:
                q = orient.clone()
                q[parity::2] = mask
                trials.append(residual(q)[parity::2])
            orient[parity::2] = masks[torch.stack(trials).argmin(0)]
        best = residual(orient).sum()
        for sweep in range(2):
            changed = False
            for j in range(k):
                for g in range(8):
                    flip = avg.new_ones(16)
                    flip[2*g:2*g+2] = -1
                    q = orient.clone()
                    q[j] *= flip[:,None]*flip[None,:]
                    loss = residual(q).sum()
                    if loss < best:
                        orient,best,changed = q,loss,True
            if not changed:
                break
