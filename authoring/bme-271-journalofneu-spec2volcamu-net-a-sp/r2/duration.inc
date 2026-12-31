        def bouts(e):
            # Augment the hidden state by elapsed bout age. A censored
            # terminal bout needs no observed transition at the run end.
            k,n,_ = e.shape
            a = max(2,n//8)
            b = max(a,n//4)
            hazard = np.zeros(b)
            hazard[a-1:] = 1./np.arange(b-a+1,0,-1)
            likelihood = np.exp(e[:,:,:,None])
            fwd = np.zeros((k,n,2,b))
            fwd[:,0,:,0] = .5
            logz = np.zeros(k)
            for t in range(n):
                if t:
                    prev = fwd[:,t-1]
                    fwd[:,t,:,0] = prev[:,::-1]@hazard
                    fwd[:,t,:,1:] = prev[:,:,:-1]*(1-hazard[:-1])
                fwd[:,t] *= likelihood[:,t]
                z = fwd[:,t].sum((1,2))
                logz += np.log(z)
                fwd[:,t] /= z[:,None,None]
            rev = np.ones_like(fwd[:,0])
            for t in reversed(range(n)):
                fwd[:,t] *= rev
                fwd[:,t] /= fwd[:,t].sum((1,2),keepdims=True)
                nxt = rev*likelihood[:,t]
                rev = nxt[:,::-1,:1]*hazard
                rev[:,:,:-1] += nxt[:,:,1:]*(1-hazard[:-1])
                rev /= rev.sum((1,2),keepdims=True)
            return logz, 2*fwd[:,:,1].sum(2)-1
        blocks = [bouts(e) for e in np.array_split(emission,3,axis=1)]
        orientation = sum(z for z,_ in blocks).argmax()
        state = np.concatenate([v[orientation] for _,v in blocks])
