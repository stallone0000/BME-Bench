    def associate(self, frames, spacing, dt):
        # Optimize the closed path, conditioning on its initial candidate.
        points = [np.array([p["center"] for p,w in row]) for row in frames]
        def penalty(pair):
            p,w=pair
            return sum(np.clip(9.-c["log_score"],0,18)+3.*(not c["keep"]) for c in (p,w))
        costs = [np.array([penalty(pair) for pair in row]) for row in frames]
        transitions = [np.sum((points[t-1][:,None]-points[t][None,:])**2,axis=-1)
                       * (.020*spacing**2) for t in range(len(frames))]
        best=np.inf
        for j in range(len(frames[0])):
            E=np.full(len(frames[0]),np.inf)
            E[j]=costs[0][j]
            path=[]
            for edge,obs in zip(transitions[1:],costs[1:]):
                joint=E[:,None]+edge
                path.append(joint.argmin(axis=0))
                E=joint.min(axis=0)+obs
            E+=transitions[0][:,j]
            if E.min()<best:
                best=E.min()
                seq=[E.argmin()]
                for pred in path[::-1]:
                    seq.append(pred[seq[-1]])
                result=np.array(seq[::-1])
        return result

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        from scipy.ndimage import map_coordinates, gaussian_filter1d
        ray=np.arange(72)*np.pi/36
        r=np.arange(0,32,.25)
        uv=np.array([np.sin(ray), np.cos(ray)])[:,:,None]*r
        bands=np.stack([map_coordinates(l,c[:,None,None]+uv,order=0)
                         for l,c in zip(labels,centers)])
        return gaussian_filter1d(np.stack([(bands==1).sum(-1),(bands>0).sum(-1)],1)*.25,
                                 1.45,axis=2,mode="wrap")
