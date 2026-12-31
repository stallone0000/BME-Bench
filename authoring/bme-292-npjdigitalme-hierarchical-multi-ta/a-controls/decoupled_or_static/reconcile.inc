    def reconcile(self, heads):
        # Weighted median on nested masses, preserving conditional odds.
        from scipy.special import softmax
        b,c,f = (softmax(heads[k],axis=1) for k in ('binary','coarse','fine'))
        healthy = np.median(np.stack([b[:,0],c[:,0],f[:,0]]),axis=0)
        group = c[:,1:]/c[:,1:].sum(1,keepdims=True)
        sub = f[:,1:5].sum(1)/(1-f[:,0]+1.e-14)
        neuro = .5*(group[:,0]+sub)*(1-healthy)
        ortho = 1-healthy-neuro
        for sl,mass in [(slice(1,5),neuro),(slice(5,None),ortho)]:
            f[:,sl] *= mass[:,None]/f[:,sl].sum(1,keepdims=True)
        f[:,0] = healthy
        c = f@self.fine_to_coarse_mat.numpy()
        return c@self.coarse_to_binary_mat.numpy(),c,f
