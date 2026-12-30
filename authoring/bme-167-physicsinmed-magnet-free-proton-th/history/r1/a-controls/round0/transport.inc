        c = case
        xyz = np.array([p.coords() for p in points])
        slot = np.array([p.sections for p in points])
        times = np.array([p.t for p in points])
        knots = c['clock']
        x,y,z = c['vox'].T
        a,b = (x+40)//2,(y+30)//2
        rho = np.interp(c['hu']+1000, *self.HU_to_RSP.T)
        sums = rho.cumsum(axis=2)
        moving = z >= 35
        part = sums[a,b,z] - moving*sums[a,b,34]
        jac = (sums[a,b,z+1]-sums[a,b,z-1])*.5
        self.mesh_y_mm_wed = y
        # The fixed entrance is sampled at the displaced world x.
        entrance = sums[:,b,34]
        last = entrance.shape[0] - 1
        voxel = np.arange(len(x))
        out = []
        for trace in c['traces']:
            dose = np.zeros((len(points),len(x)))
            for frac, w in ((0.,1/6),(.5,4/6),(1.,1/6)):
                t = times + frac*c['dwell'][slot]
                k = np.clip(knots.searchsorted(t,side='right')-1,0,len(knots)-2)
                f = (t-knots[k])/(knots[k+1]-knots[k])
                dx = (1-f)*trace[slot,k]+f*trace[slot,k+1]
                # Each block shares the same query grid in the reference frame.
                for start in range(0,len(points),256):
                    sl = slice(start,start+256)
                    shift = dx[sl,None] * moving
                    self.mesh_x_mm_wed = x + shift
                    # Extend the CT at both edges without moving the beam sample.
                    u = np.clip((self.mesh_x_mm_wed + 40.0) / 2.0, 0.0, last)
                    left = np.floor(u).astype(np.intp)
                    right = np.minimum(left + 1, last)
                    frac_x = u - left
                    depth = ((1 - frac_x) * entrance[left, voxel]
                             + frac_x * entrance[right, voxel])
                    self.mesh_z_mm_wed = part + moving*depth
                    xx,yy,r = xyz[sl].T
                    dose[sl] += self.generate_beam(xx[:,None],yy[:,None],194-r[:,None],w*2000*jac)
            out.append(dose)
        return np.array(out)
