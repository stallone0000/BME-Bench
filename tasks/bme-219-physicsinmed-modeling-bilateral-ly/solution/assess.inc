        posterior = []
        for draw, cal in zip(case['theta'],case['cal']):
            model = Bilateral(draw)
            ev = {}
            for name,s in [('ipsi',slice(4)), ('contra',slice(4,8))]:
                ev[name] = getattr(model,name).evidence(case['scans'][:,s],cal[:,s])
            posterior.append(model.posterior_state_dist(ev))
        p = np.stack(posterior)
        # Subset mass for every field.
        mass = p.reshape(len(p),256).copy()
        for j in range(8):
            view = mass.reshape(len(p),-1,2,1<<j)
            view[:,:,1] += view[:,:,0]
        return p, 1-mass
