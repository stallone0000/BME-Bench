        import numpy as np
        from scipy.spatial.distance import cdist
        from scipy.linalg import eigh
        n = len(target)
        ed = target[:,0].numpy()
        residual = (target[:,:1]-target).numpy().reshape(n,-1)
        y = np.column_stack((ed,residual)).astype(float)
        kernels = []
        for block in local:
            x = block.reshape(len(block),-1)
            train = x[:n]
            x = ((x-train.mean(0))/(train.std(0)+.001)).clip(-3,3)
            x /= np.sqrt(x.shape[1])
            kernels.append(x@x[:n].T+np.exp(-cdist(x,x[:n],'sqeuclidean')/2))
        # Tune activation-heavy, recovery-heavy and balanced multiview kernels,
        # with leave-one-out regularization per output group.
        preds, risks = [], []
        for w in ([.05,.1,.7,.05,.1],[.1,.2,.05,.4,.25],[.25,.25,.15,.15,.2]):
            k = sum(a*k for a,k in zip(w,kernels))
            ev,u = eigh(k[:n])
            design = k[n:]@u
            coeff = u.T@(y-y.mean(0))
            for reg in (.02,.1,.5,2):
                inv = 1/(ev+reg)
                err = (u@(inv[:,None]*coeff))/((u*u)@inv)[:,None]
                risks.append([np.mean(err[:,:8]**2),np.mean(err[:,8:]**2)])
                preds.append(design@(inv[:,None]*coeff)+y.mean(0))
        i,j = np.argmin(risks,axis=0)
        size = preds[i][:,:8].clip(14,35)
        disp = preds[j][:,8:].reshape(-1,13,8).clip(0,16)
        return torch.from_numpy((size[:,None]-disp).clip(4,40))
