        # Obtain evidence for each network axis. The sign is not identifiable
        # in the EEG alone. High-variance early responses give weaker evidence.
        net = np.array([np.roll([1.,1.,1.,-1.,-1.,-1.],i) for i in range(3)])
        early = X[:,:,:4]
        ev = net@early.mean(2).T / 6
        residual = early[None,:,:,:]-net[:,None,:,None]*ev[:,:,None,None]
        var = .011+(residual**2).mean((2,3))*.14
        logits = np.clip(.16*ev/var,-4.,4.)
        emission = np.stack([-logits,logits],axis=-1)
        def messages(e):
            msg = np.zeros_like(e)
            logP = np.log([[.88,.12],[.12,.88]])
            for t in range(1,e.shape[1]):
                prev = e[:,t-1]+msg[:,t-1]
                msg[:,t] = np.logaddexp(prev[:,:1]+logP[0],prev[:,1:]+logP[1])
            return msg
        evidence = np.zeros(3)
        expectation = []
        for block in np.array_split(emission,3,axis=1):
            fwd = messages(block)
            sm = block+fwd+messages(block[:,::-1])[:,::-1]
            expectation.append(np.tanh(.5*(sm[:,:,1]-sm[:,:,0])))
            evidence += np.logaddexp.reduce((fwd+block)[:,-1],axis=1)
        state = np.concatenate(expectation,axis=1)[evidence.argmax()]
        # Competing vascular polarities must each explain a common history
        # and the same spatial distribution throughout the paired run.
        vascular = (1+np.array([-.48,.48])[:,None,None]*state[None,:,None])
        prior = (prior[:,None]*vascular[None]).reshape(-1,len(X),1)
